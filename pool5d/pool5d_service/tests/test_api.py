"""/v1 评分接口与后台接口的端到端测试（TestClient，不监听端口、不访问网络）。

覆盖：鉴权（缺失 / 无效 / 禁用 / 过期 / 限频 / 日配额）、评分与返回结构、日期与 stale 语义、
异步任务、某日打分表、状态与模型接口、模型热加载与固定、后台登录 / 概览 / 密钥 / 配置 / 自检、
启动时的配置检查、请求体大小限制、后台页面与 Swagger 可访问。
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import numpy as np
from fastapi import HTTPException
from fastapi.testclient import TestClient

from pool5d_service.tests.helpers import INSTS, ServiceCase, add_api_key, write_bundle, write_snapshot, write_state

DAY = "2024-05-10"
NEXT = "2024-05-13"
CAL = ["2024-05-06", "2024-05-07", "2024-05-08", "2024-05-09", DAY]
# 当日名单：U2 与股票池只有 SH600001 重叠，方便区分 in_u2 / in_pool
U2 = INSTS[0:4]
POOL = ["SH600001", "SZ000002", "SZ300750", "SZ300759"]
KEY = "p5d-" + "a" * 32
AUTH = {"X-API-Key": KEY}
OTHER = "p5d-" + "b" * 32
SCORE_ROW_KEYS = ["detail", "domain_pct", "in_pool", "in_u2", "inst", "name", "pool_pct", "rank", "score", "suggest_hold", "ts_code"]


def _code(resp) -> str:
    return resp.json()["detail"]["code"]


class ApiCase(ServiceCase):
    def setUp(self):
        super().setUp()
        self.s = self.settings()
        write_bundle(self.s.models_dir, "v1")
        write_state(self.s.data_dir, CAL)
        self.frame = write_snapshot(self.s.data_dir, DAY, pool=POOL, u2=U2)

    def _open(self):
        """建应用并返回 TestClient。用法 ``with self._open() as c:``——进入 with 才会跑 lifespan（加载模型、起写库线程）。"""
        from pool5d_service.app.main import create_app

        self.app = create_app(self.s)
        return TestClient(self.app)

    def _admin(self, client):
        r = client.post("/api/admin/login", json={"username": "admin", "password": "test-password"})
        self.assertEqual(r.status_code, 200, r.text)
        return {"Authorization": "Bearer " + r.json()["token"]}


class TestHealth(ApiCase):
    def test_readyz_ok(self):
        with self._open() as c:
            self.assertEqual(c.get("/healthz").json()["status"], "ok")
            r = c.get("/readyz")
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertTrue(body["ready"])
            self.assertEqual((body["ready_date"], body["model"]), (DAY, "v1"))

    def test_readyz_503_without_snapshot(self):
        with self._open() as c:
            for p in self.s.snapshots_dir.glob(f"{DAY}.*"):
                p.unlink()
            r = c.get("/readyz")
            self.assertEqual(r.status_code, 503)
            self.assertFalse(r.json()["ready"])
            self.assertEqual(len(r.json()["reasons"]), 1)
            self.assertIn("特征快照", r.json()["reasons"][0])

    def test_data_not_ready_when_no_snapshots(self):
        with self._open() as c:
            for p in self.s.snapshots_dir.glob(f"{DAY}.*"):
                p.unlink()
            add_api_key(self.app, raw=KEY)
            r = c.post("/v1/score", json={}, headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (503, "data_not_ready"))
            self.assertEqual(r.json()["detail"]["expected_date"], DAY)


class TestAuth(ApiCase):
    def test_key_required_and_valid_forms(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)

            r = c.get("/v1/status")
            self.assertEqual((r.status_code, r.json()["detail"]["code"]), (401, "missing_api_key"))
            for h in ({"X-API-Key": "p5d-wrong"}, {"X-API-Key": "no-prefix"}):
                r = c.get("/v1/status", headers=h)
                self.assertEqual((r.status_code, r.json()["detail"]["code"]), (401, "invalid_api_key"), h)
            # Bearer 形式只接受 p5d- 前缀的密钥（后台令牌不能拿来调 /v1）；别的内容等于没带密钥
            r = c.get("/v1/status", headers={"Authorization": "Bearer something-else"})
            self.assertEqual((r.status_code, r.json()["detail"]["code"]), (401, "missing_api_key"))
            self.assertEqual(c.get("/v1/status", headers={"Authorization": "Bearer " + KEY}).status_code, 200)

    def test_disabled_and_expired_keys(self):
        with self._open() as c:
            add_api_key(self.app, name="off", raw=OTHER, enabled=False)
            add_api_key(self.app, name="old", raw="p5d-" + "c" * 32, expires_at=datetime.now(timezone.utc) - timedelta(days=1))
            r = c.get("/v1/status", headers={"X-API-Key": OTHER})
            self.assertEqual((r.status_code, r.json()["detail"]), (403, {"code": "key_disabled", "message": "API 密钥已被禁用或吊销"}))
            r = c.get("/v1/status", headers={"X-API-Key": "p5d-" + "c" * 32})
            self.assertEqual((r.status_code, r.json()["detail"]["code"]), (403, "key_expired"))

    def test_rate_limit(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY, rate_limit_per_min=2)
            self.assertEqual(c.get("/v1/model", headers=AUTH).status_code, 200)
            self.assertEqual(c.get("/v1/model", headers=AUTH).status_code, 200)
            r = c.get("/v1/model", headers=AUTH)
            self.assertEqual((r.status_code, r.headers["Retry-After"], r.json()["detail"]["code"]), (429, "60", "rate_limited"))
            r = c.get("/api/admin/keys", headers=AUTH)                               # 业务密钥不是管理员
            self.assertEqual((r.status_code, r.json()["detail"]["code"]), (401, "not_logged_in"))

    def test_key_created_outside_the_service_is_recognised(self):
        """create-key 命令行是另一个进程直接写库，服务的密钥镜像里没有它：不重启也要能用来调用。"""
        with self._open() as c:
            from pool5d_service.app.auth import hash_key
            from pool5d_service.app.db import make_engine, make_session_factory
            from pool5d_service.app.db_models import ApiKey

            other = make_session_factory(make_engine(self.s.db_path))()          # 另一个进程：自己的连接
            other.add(ApiKey(key_hash=hash_key(OTHER), key_prefix=OTHER[:10], name="cli", rate_limit_per_min=2, daily_quota=5))
            other.commit()
            other.close()
            self.assertNotIn(hash_key(OTHER), self.app.state.key_cache._by_hash)

            r = c.get("/v1/status", headers={"X-API-Key": OTHER})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(self.app.state.key_cache.lookup(hash_key(OTHER)).name, "cli")
            self.assertEqual(c.get("/v1/model", headers={"X-API-Key": OTHER}).status_code, 200)
            r = c.get("/v1/model", headers={"X-API-Key": OTHER})                  # 限频对回库查到的密钥照样生效
            self.assertEqual((r.status_code, _code(r)), (429, "rate_limited"))
            # 无效密钥不进镜像
            self.assertEqual(_code(c.get("/v1/status", headers={"X-API-Key": "p5d-" + "z" * 32})), "invalid_api_key")
            self.assertEqual(len(self.app.state.key_cache._by_hash), 1)

    def test_daily_quota_counted_across_sync_and_async(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY, daily_quota=2)
            self.assertEqual(c.post("/v1/score", json={}, headers=AUTH).status_code, 200)
            self.assertEqual(c.post("/v1/score/async", json={}, headers=AUTH).status_code, 202)
            self.assertEqual(c.post("/v1/score", json={}, headers=AUTH).status_code, 429)
            r = c.get("/v1/model", headers=AUTH)
            self.assertEqual((r.status_code, r.json()["detail"]["code"]), (429, "quota_exceeded"))

    def test_framework_errors_have_the_same_shape(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            r = c.get("/v1/no-such-route", headers=AUTH)
            self.assertEqual((r.status_code, r.json()["detail"]), (404, {"code": "not_found", "message": "Not Found"}))
            r = c.delete("/v1/status", headers=AUTH)
            self.assertEqual((r.status_code, r.json()["detail"]["code"]), (405, "method_not_allowed"))
            r = c.delete("/api/admin/keys/999999", headers=self._admin(c))
            self.assertEqual((r.status_code, r.json()["detail"]), (404, {"code": "key_not_found", "message": "密钥不存在"}))
            r = c.post("/api/admin/login", json={"username": "admin", "password": "bad"})
            self.assertEqual((r.status_code, r.json()["detail"]), (401, {"code": "bad_credentials", "message": "用户名或密码错误"}))


class TestScore(ApiCase):
    def test_sync_score_structure(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            r = c.post("/v1/score", json={"instruments": ["600519.SH", "SZ300750", "000001", "601318"]}, headers=AUTH)
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            self.assertEqual((body["date"], body["stale"], body["expected_date"], body["ready_date"]), (DAY, False, DAY, DAY))
            self.assertEqual((r.headers["X-Data-Date"], r.headers["X-Stale"], r.headers["X-Expected-Date"]), (DAY, "false", DAY))
            self.assertEqual((body["model"]["version"], body["model"]["loaded"], body["model"]["topk"]), ("v1", True, 3))
            self.assertEqual(body["request"], {"date": None, "instruments": 4, "n_instruments": 4, "topk": 3})
            # 排名特征的候选集 = 当日 U2 ∪ 清单（去重、都有行情）：U2 4 只 + 清单里的 SZ300750、SZ000001
            self.assertEqual(body["context"], {"universe": "u2", "u2_size": 4, "pool_size": 4, "n_ranked": 6})
            scores = body["scores"]
            self.assertEqual({s["inst"] for s in scores}, {"SH600519", "SZ300750", "SZ000001"})
            self.assertEqual([s["rank"] for s in scores], [1, 2, 3])                               # 按分数从高到低
            self.assertTrue(all(scores[i]["score"] >= scores[i + 1]["score"] for i in range(len(scores) - 1)))
            self.assertEqual([s["ts_code"] for s in scores], [s["inst"][2:] + "." + s["inst"][:2] for s in scores])
            self.assertEqual([s["name"] for s in scores], ["股票" + s["inst"][2:] for s in scores])
            self.assertEqual([round(s["pool_pct"], 6) for s in scores], [1.0, 0.5, 0.0])
            self.assertEqual(body["skipped"], [{"instrument": "601318.SH", "inst": "SH601318", "reason": "no_quote"}])
            by = {s["inst"]: s for s in scores}
            self.assertEqual((by["SZ300750"]["in_pool"], by["SZ300750"]["in_u2"]), (True, False))
            self.assertEqual((by["SH600519"]["in_pool"], by["SH600519"]["in_u2"]), (False, True))
            self.assertEqual(sum(1 for s in scores if s["suggest_hold"]), 3)        # topk=3：全部建议持有
            self.assertEqual(sorted(by["SH600519"]), SCORE_ROW_KEYS)
            detail = by["SH600519"]["detail"]
            self.assertEqual(sorted(detail), ["amt20_yi", "circ_mv_yi", "close", "pct_chg", "ret3", "ret5"])
            row = self.frame.loc["SH600519"]
            self.assertAlmostEqual(detail["close"], float(row["close"]), places=9)
            self.assertAlmostEqual(detail["pct_chg"], float(row["pct_chg"]), places=9)
            self.assertAlmostEqual(detail["ret5"], float(np.float32(row["X_RET5"])), places=6)
            self.assertAlmostEqual(detail["ret3"], float(row["ret3"]), places=9)
            self.assertAlmostEqual(detail["amt20_yi"], float(row["amt20"]) / 1e8, places=12)
            self.assertAlmostEqual(detail["circ_mv_yi"], float(row["circ_mv"]) / 1e8, places=9)
            self.assertIsInstance(by["SH600519"]["domain_pct"], float)
            self.assertGreaterEqual(body["timings"]["score_ms"], 0.0)
            self.assertGreaterEqual(body["timings"]["total_ms"], body["timings"]["score_ms"])

    def test_score_without_instruments_uses_pool_and_flags(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            body = c.post("/v1/score", json={"with_detail": False, "with_domain_pct": False, "topk": 1}, headers=AUTH).json()
            self.assertEqual(body["request"], {"date": None, "instruments": "pool", "n_instruments": 4, "topk": 1})
            self.assertEqual({s["inst"] for s in body["scores"]}, set(POOL))
            self.assertTrue(all(s["in_pool"] for s in body["scores"]))
            self.assertEqual(sorted(body["scores"][0]), [k for k in SCORE_ROW_KEYS if k not in ("detail", "domain_pct")])
            self.assertEqual(sum(1 for s in body["scores"] if s["suggest_hold"]), 1)
            self.assertEqual(body["skipped"], [])
            self.assertEqual(body["context"]["n_ranked"], 7)        # U2 4 只 ∪ 股票池 4 只，重叠 1 只

    def test_dedup_and_case_insensitive_codes(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            body = c.post("/v1/score", json={"instruments": ["600519.SH", "sh600519", "600519", "SH600519"]}, headers=AUTH).json()
            self.assertEqual((body["request"]["instruments"], [s["inst"] for s in body["scores"]]), (1, ["SH600519"]))

    def test_detail_prefers_pool_build_values(self):
        """股票池成员的明细优先用建池时落盘的数值（停牌日跳过的窗口），缺的列再用快照里的补。"""
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            self.s.pool_dir.mkdir(parents=True, exist_ok=True)
            import pandas as pd

            pd.DataFrame({"inst": ["SZ000002", "SH600001"], "trade_date": [DAY, DAY], "close": [7.5, 8.5], "pct_chg": [0.01, -0.01],
                          "ret5": [0.02, 0.03], "ret3": [0.04, 0.05], "amt20": [1.5e8, 2.5e8], "circ_mv": [3.0e10, 4.0e10]}
                         ).to_parquet(self.s.pool_dir / "pool.parquet", index=False)
            body = c.post("/v1/score", json={}, headers=AUTH).json()
            by = {s["inst"]: s["detail"] for s in body["scores"]}
            self.assertEqual(by["SZ000002"]["close"], 7.5)
            self.assertEqual(by["SZ000002"]["amt20_yi"], 1.5)
            self.assertEqual(by["SZ000002"]["circ_mv_yi"], 300.0)
            # 池里的其他成员不在 pool.parquet 里：明细退回快照里的列
            self.assertAlmostEqual(by["SZ300750"]["close"], float(self.frame.loc["SZ300750", "close"]), places=9)

    def test_default_topk_from_config(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            admin = self._admin(c)
            self.assertEqual(c.put("/api/admin/config", json={"default_topk": 2}, headers=admin).status_code, 200)
            body = c.post("/v1/score", json={}, headers=AUTH).json()
            self.assertEqual((body["request"]["topk"], sum(1 for s in body["scores"] if s["suggest_hold"])), (2, 2))
            body = c.post("/v1/score", json={"topk": 4}, headers=AUTH).json()             # 请求里的优先于配置
            self.assertEqual((body["request"]["topk"], sum(1 for s in body["scores"] if s["suggest_hold"])), (4, 4))

    def test_validation_errors(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            r = c.post("/v1/score", json={"instruments": ["abc"]}, headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (422, "bad_instrument"))
            r = c.post("/v1/score", json={"instruments": []}, headers=AUTH)                # 空清单 ≠ 省略（省略才是股票池全体）
            self.assertEqual((r.status_code, _code(r)), (422, "invalid_request"))
            self.assertIn("省略", r.json()["detail"]["message"])
            for bad in ("2024/13/40", "xyz", "2024-5-9", "202405"):
                r = c.post("/v1/score", json={"date": bad}, headers=AUTH)
                self.assertEqual((r.status_code, _code(r)), (422, "bad_date"), bad)
            r = c.post("/v1/score", json={"date": "2024-05-09"}, headers=AUTH)           # 这天确实没有快照
            self.assertEqual((r.status_code, _code(r), r.json()["detail"]["ready_date"]), (404, "snapshot_missing", DAY))
            r = c.post("/v1/score", json={"date": "20240510"}, headers=AUTH)             # 紧凑写法也认
            self.assertEqual((r.status_code, r.json()["date"]), (200, DAY))
            for bad in ({"topk": 0}, {"topk": 51}, {"wait_seconds": -1}, {"instruments": "600519.SH"}, {"with_detail": "maybe"}):
                r = c.post("/v1/score", json=bad, headers=AUTH)
                self.assertEqual((r.status_code, _code(r)), (422, "invalid_request"), bad)
            r = c.post("/v1/score", json={"on_stale": "nope"}, headers=AUTH)
            self.assertEqual(r.status_code, 422)
            r = c.post("/v1/score", json={"instrumens": ["600519.SH"]}, headers=AUTH)    # 字段名写错不能被静默忽略
            self.assertEqual((r.status_code, _code(r)), (422, "invalid_request"))
            self.assertIn("instrumens", json.dumps(r.json(), ensure_ascii=False))
            r = c.post("/v1/score", content=b"not json", headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (422, "invalid_request"))

    def test_too_many_instruments(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            admin = self._admin(c)
            self.assertEqual(c.put("/api/admin/config", json={"max_instruments": 5}, headers=admin).status_code, 200)
            r = c.post("/v1/score", json={"instruments": [f"{600000 + i}" for i in range(6)]}, headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (422, "too_many_instruments"))
            self.assertIn("5 只", r.json()["detail"]["message"])
            # 上限之内的清单：一部分没有行情的被跳过，其余照常打分
            body = c.post("/v1/score", json={"instruments": [f"{600000 + i}" for i in range(5)]}, headers=AUTH).json()
            self.assertEqual((len(body["scores"]), [s["inst"] for s in body["skipped"]]), (3, ["SH600002", "SH600003"]))

    def test_no_scorable(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            r = c.post("/v1/score", json={"instruments": ["601318", "601398"]}, headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (422, "no_scorable"))

    def test_model_not_loaded(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            self.app.state.models._active = None
            r = c.post("/v1/score", json={}, headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (503, "model_not_loaded"))

    def test_feature_mismatch(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            cols = [c for c in self.frame.columns if c != "KMID"]
            write_snapshot(self.s.data_dir, DAY, frame=self.frame[cols], pool=POOL, u2=U2)
            r = c.post("/v1/score", json={}, headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (422, "feature_mismatch"))
            self.assertIn("KMID", r.json()["detail"]["message"])


class TestStale(ApiCase):
    """最新快照落后于期望就绪日（日历里已经有下一天）时的三种 on_stale 行为。"""

    def setUp(self):
        super().setUp()
        write_state(self.s.data_dir, CAL, forward=[NEXT])

    def _patch_poll(self, seconds):
        import pool5d_service.app.score_api as api

        old = api.WAIT_POLL_SECONDS
        api.WAIT_POLL_SECONDS = seconds
        self.addCleanup(setattr, api, "WAIT_POLL_SECONDS", old)

    def test_default_is_409(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            r = c.post("/v1/score", json={}, headers=AUTH)
            self.assertEqual(r.status_code, 409)
            d = r.json()["detail"]
            self.assertEqual((d["code"], d["ready_date"], d["expected_date"]), ("stale", DAY, NEXT))
            self.assertIn("还没更新", d["message"])
            self.assertIn("pipeline", d)
            st = c.get("/v1/status", headers=AUTH).json()
            self.assertEqual((st["ready_date"], st["expected_date"], st["stale"]), (DAY, NEXT, True))
            self.assertEqual((st["calendar"]["n_days"], st["calendar"]["forward_last"]), (5, NEXT))
            self.assertEqual(c.get("/readyz").status_code, 200)                  # 数据落后不影响"就绪"

    def test_409_reports_the_running_pipeline(self):
        """流水线正在跑时，409 里的 pipeline 是正在跑的那一次（阶段、说明），调用方据此决定要不要 wait。"""
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            runner = self.app.state.runner
            runner._current = {"run_id": "r1", "trigger": "catchup", "pid": 0, "force": False, "started_at": "2024-05-13 10:00:00",
                               "stage": "snapshot", "message": "生成特征快照", "prev_run_id": "", "_t0": time.time()}
            with mock.patch.object(runner, "is_running", return_value=True):
                r = c.post("/v1/score", json={}, headers=AUTH)
            d = r.json()["detail"]
            self.assertEqual((r.status_code, d["code"]), (409, "stale"))
            self.assertEqual({k: d["pipeline"][k] for k in ("trigger", "stage", "message")}, {"trigger": "catchup", "stage": "snapshot", "message": "生成特征快照"})
            self.assertIn("流水线正在运行（snapshot 生成特征快照）", d["message"])

    def test_last_run_survives_restart(self):
        """"最近一次运行"重启后还在（启动时从库里的运行记录读回来），409 与 /v1/status 不会显示成还没跑过。"""
        with self._open():
            self.app.state.runner._record({
                "run_id": "20240513_100000_000", "trigger": "cron", "status": "failed", "exit_code": 4, "stage": "ext",
                "error": "等待 2024-05-13 的行情（Tushare 尚未发布）", "message": "等待 2024-05-13 的行情", "ready_date": DAY,
                "target_date": NEXT, "duration_s": 12.5, "started_at": "2024-05-13 09:40:00", "finished_at": "2024-05-13 09:40:12",
                "summary": {"message": "等待 2024-05-13 的行情", "n_stocks": 3}})
        with self._open() as c:                                  # 同一个数据目录与库再起一次 = 重启
            add_api_key(self.app, raw=KEY)
            last = self.app.state.runner.status()["last"]
            self.assertEqual((last["run_id"], last["status"], last["message"], last["finished_at"], last["summary"]["n_stocks"]),
                             ("20240513_100000_000", "failed", "等待 2024-05-13 的行情", "2024-05-13 09:40:12", 3))
            d = c.post("/v1/score", json={}, headers=AUTH).json()["detail"]
            self.assertEqual({k: d["pipeline"][k] for k in ("status", "trigger", "message")},
                             {"status": "failed", "trigger": "cron", "message": "等待 2024-05-13 的行情（Tushare 尚未发布）"})
            self.assertNotIn("流水线正在运行", d["message"])
            st = c.get("/v1/status", headers=AUTH).json()
            self.assertEqual((st["pipeline"]["last"]["status"], st["pipeline"]["running"]), ("failed", False))

    def test_409_without_stage_info(self):
        """正在跑但还不知道阶段：提示语里不留空括号。"""
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            runner = self.app.state.runner
            runner._current = {"run_id": "r2", "trigger": "cron", "pid": 0, "force": False, "started_at": "2024-05-13 10:00:00",
                               "stage": "", "message": "", "prev_run_id": "", "_t0": time.time()}
            with mock.patch.object(runner, "is_running", return_value=True):
                d = c.post("/v1/score", json={}, headers=AUTH).json()["detail"]
            self.assertTrue(d["message"].endswith("；流水线正在运行"), d["message"])
            self.assertNotIn("（）", d["message"])

    def test_fallback_returns_old_day_flagged(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            r = c.post("/v1/score", json={"on_stale": "fallback"}, headers=AUTH)
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual((body["stale"], body["date"], body["expected_date"], body["ready_date"]), (True, DAY, NEXT, DAY))
            self.assertEqual((r.headers["X-Stale"], r.headers["X-Expected-Date"], r.headers["X-Data-Date"]), ("true", NEXT, DAY))
            # 显式指定日期：即使落后也照打，只是把 stale 标出来
            r = c.post("/v1/score", json={"date": "20240510"}, headers=AUTH)
            self.assertEqual((r.status_code, r.json()["stale"], r.json()["date"]), (200, True, DAY))

    def test_wait_times_out_without_pipeline(self):
        self._patch_poll(0.02)
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            t0 = time.monotonic()
            r = c.post("/v1/score", json={"on_stale": "wait", "wait_seconds": 0.4}, headers=AUTH)
            self.assertEqual(r.status_code, 409)
            self.assertGreaterEqual(time.monotonic() - t0, 0.4)
            self.assertIn("等待 1 秒后数据仍未更新", r.json()["detail"]["message"])
            # 等的那一天一直没有：指名要它就是 404，而不是悄悄退回旧的一天
            r = c.post("/v1/score", json={"date": NEXT, "on_stale": "wait", "wait_seconds": 0.2}, headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (404, "snapshot_missing"))

    def test_wait_returns_once_pipeline_publishes(self):
        self._patch_poll(0.05)
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            out: dict = {}

            def call():
                out["resp"] = c.post("/v1/score", json={"on_stale": "wait", "wait_seconds": 10}, headers=AUTH)

            t = threading.Thread(target=call)
            t.start()
            time.sleep(0.5)
            write_snapshot(self.s.data_dir, NEXT, seed=1, pool=POOL, u2=U2)
            t.join(20)
            self.assertFalse(t.is_alive())
            r = out["resp"]
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual((r.json()["date"], r.json()["stale"], r.headers["X-Stale"]), (NEXT, False, "false"))

    def test_wait_seconds_capped_by_config(self):
        self._patch_poll(0.02)
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            admin = self._admin(c)
            self.assertEqual(c.put("/api/admin/config", json={"wait_seconds_max": 0}, headers=admin).status_code, 200)
            t0 = time.monotonic()
            r = c.post("/v1/score", json={"on_stale": "wait", "wait_seconds": 30}, headers=AUTH)
            self.assertLess(time.monotonic() - t0, 5)
            self.assertEqual((r.status_code, _code(r)), (409, "stale"))
            self.assertIn("当天的数据还没更新", r.json()["detail"]["message"])

    def test_expected_date_semantics(self):
        from pool5d_service.app.auth import BJT
        from pool5d_service.app.scoring import expected_date

        def at(d, h, m):
            return datetime(2024, 5, d, h, m, tzinfo=BJT)

        days = ["2024-05-09", DAY, NEXT]          # 05-11 / 05-12 是周末；05-13 是已知的下一个交易日
        self.assertEqual(expected_date(days, at(13, 17, 59), "18:00"), DAY)      # 交易日当天，还没到 18:00
        self.assertEqual(expected_date(days, at(13, 18, 0), "18:00"), NEXT)      # 到点了
        self.assertEqual(expected_date(days, at(13, 17, 0), "17:00"), NEXT)      # 把期望时间调早
        self.assertEqual(expected_date(days, at(13, 9, 0), "18:00"), DAY)
        self.assertEqual(expected_date(days, at(12, 10, 0), "18:00"), DAY)       # 周日：不能把周一当成应当就绪
        self.assertEqual(expected_date(days, at(11, 10, 0), "18:00"), DAY)       # 周六
        self.assertEqual(expected_date(days, at(14, 10, 0), "18:00"), NEXT)      # 日历之后的日子：仍是最后一个已知交易日
        self.assertEqual(expected_date(days, at(9, 10, 0), "18:00"), "2024-05-09")   # 已知的第一个交易日
        # 没有交易日历（数据卷还没初始化）：按工作日近似
        self.assertEqual(expected_date([], at(13, 19, 0), "18:00"), "2024-05-13")
        self.assertEqual(expected_date([], at(13, 9, 0), "18:00"), DAY)
        self.assertEqual(expected_date([], at(11, 9, 0), "18:00"), DAY)


class TestAsync(ApiCase):
    def _wait_done(self, c, task_id, headers, timeout=15.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            task = c.get(f"/v1/tasks/{task_id}", headers=headers).json()
            if task["status"] in ("succeeded", "failed"):
                return task
            time.sleep(0.05)
        self.fail("异步任务超时未结束")

    def test_async_matches_sync(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            req = {"instruments": ["600519.SH", "000001", "300750"], "topk": 2}
            r = c.post("/v1/score/async", json=req, headers=AUTH)
            self.assertEqual(r.status_code, 202, r.text)
            self.assertEqual(r.json()["status"], "queued")
            self.assertEqual(r.json()["status_url"], f"/v1/tasks/{r.json()['task_id']}")
            task = self._wait_done(c, r.json()["task_id"], AUTH)
            self.assertEqual(task["status"], "succeeded", task)
            self.assertEqual(task["model"], "v1")
            self.assertIsNone(task["error"])
            self.assertGreaterEqual(task["finished_at"], task["created_at"])
            sync = c.post("/v1/score", json=req, headers=AUTH).json()
            self.assertEqual(task["result"]["scores"], sync["scores"])
            self.assertEqual(task["result"]["skipped"], sync["skipped"])
            self.assertEqual(task["result"]["context"], sync["context"])
            self.assertNotIn("params", task)
            self.assertNotIn("api_key_id", task)

    def test_task_failure_is_reported_not_raised(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            r = c.post("/v1/score/async", json={"date": "2024-05-09"}, headers=AUTH)
            task = self._wait_done(c, r.json()["task_id"], AUTH)
            self.assertEqual(task["status"], "failed")
            self.assertEqual((task["error"]["status_code"], task["error"]["code"]), (404, "snapshot_missing"))

    def test_task_isolated_per_key_and_preflight(self):
        with self._open() as c:
            add_api_key(self.app, name="a", raw=KEY)
            add_api_key(self.app, name="b", raw=OTHER)
            r = c.post("/v1/score/async", json={"instruments": ["600519.SH"]}, headers=AUTH)
            task_id = r.json()["task_id"]
            self._wait_done(c, task_id, AUTH)
            self.assertEqual(c.get(f"/v1/tasks/{task_id}", headers={"X-API-Key": OTHER}).status_code, 404)
            self.assertEqual(c.get("/v1/tasks/no-such-task", headers=AUTH).status_code, 404)
            self.assertEqual(c.get(f"/v1/tasks/{task_id}").status_code, 401)
            # 明显的错误在提交时就返回，不进任务队列
            r = c.post("/v1/score/async", json={"instruments": ["abc"]}, headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (422, "bad_instrument"))


class TestSheetsAndStatus(ApiCase):
    def test_scores_sheet(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            r = c.get(f"/v1/scores/{DAY}?limit=2", headers=AUTH)
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            self.assertEqual((body["total"], len(body["scores"]), body["cached"], body["date"]), (4, 2, False, DAY))
            self.assertEqual(body["request"], {"instruments": "pool", "topk": 3, "limit": 2})
            self.assertEqual(body["context"]["pool_size"], 4)
            self.assertEqual(body["model"]["version"], "v1")
            r2 = c.get(f"/v1/scores/20240510?limit=4", headers=AUTH)
            self.assertEqual((r2.json()["cached"], len(r2.json()["scores"])), (True, 4))
            r3 = c.get(f"/v1/scores/{DAY}?limit=4&topk=1", headers=AUTH)
            self.assertEqual(sum(1 for s in r3.json()["scores"] if s["suggest_hold"]), 1)
            r4 = c.get(f"/v1/scores/{DAY}?limit=4&with_detail=false", headers=AUTH)
            self.assertNotIn("detail", r4.json()["scores"][0])
            self.assertEqual(c.get(f"/v1/scores/{DAY}?limit=99999", headers=AUTH).json()["request"]["limit"], 5000)
            r5 = c.get("/v1/scores/2024-05-09", headers=AUTH)
            self.assertEqual((r5.status_code, _code(r5)), (404, "snapshot_missing"))
            self.assertEqual(c.get("/v1/scores/bad", headers=AUTH).status_code, 422)
            self.assertEqual(c.get(f"/v1/scores/{DAY}").status_code, 401)
            # 快照文件被流水线重写后，缓存的打分表作废重算
            write_snapshot(self.s.data_dir, DAY, seed=5, pool=POOL, u2=U2)
            r6 = c.get(f"/v1/scores/{DAY}?limit=4", headers=AUTH)
            self.assertEqual((r6.json()["cached"], r6.json()["total"]), (False, 4))
            self.assertNotEqual(r6.json()["scores"][0]["score"], body["scores"][0]["score"])
            # 每次调用都记请求日志（命中缓存的也记），只数的是打分表的总行数而不是本次返回的页
            time.sleep(1.3)
            admin = self._admin(c)
            rows = [l for l in c.get("/api/admin/logs?status=ok", headers=admin).json()["logs"] if l["endpoint"] == "/v1/scores/{date}"]
            self.assertEqual(len(rows), 6)
            self.assertEqual({(l["n_instruments"], l["n_scored"], l["model"], l["date"]) for l in rows}, {(4, 4, "v1", DAY)})
            self.assertTrue(all(l["score_ms"] == 0 for l in rows))

    def test_status_and_model(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            st = c.get("/v1/status", headers=AUTH).json()
            self.assertEqual(st["ready_date"], DAY)
            self.assertEqual(st["stale"], False)
            self.assertEqual(st["pipeline"]["enabled"], False)
            self.assertIsNone(st["pipeline"]["last"])
            self.assertEqual(st["snapshots"], {"first": DAY, "last": DAY, "count": 1})
            self.assertEqual((st["calendar"]["n_days"], st["calendar"]["source"]), (5, "test"))
            self.assertEqual((st["mongo"]["ok"], st["tushare"]["configured"]), (False, False))
            self.assertEqual(st["limits"], {"max_instruments": 2000, "default_topk": 0, "wait_seconds_max": 120})
            self.assertTrue(st["server_time"])
            m = c.get("/v1/model", headers=AUTH).json()
            self.assertEqual((m["active"]["version"], m["current"], m["pin"], m["follow_current"]), ("v1", "v1", "", True))
            self.assertEqual((m["active"]["n_models"], m["active"]["n_features"], m["active"]["universe"]), (1, 9, "u2"))
            self.assertEqual([v["version"] for v in m["versions"]], ["v1"])
            self.assertTrue(m["versions"][0]["loaded"] and m["versions"][0]["is_current"])
            self.assertNotIn("_models", m["active"])
            self.assertNotIn("_dir", m["active"])

    def test_model_hot_swap_and_pin(self):
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            admin = self._admin(c)
            write_bundle(self.s.models_dir, "v2", current=True)
            self.assertEqual(c.get("/v1/model", headers=AUTH).json()["active"]["version"], "v1")     # 还没到轮询时间
            self.assertIsNone(self.app.state.models.check())
            self.assertEqual(self.app.state.models.check(force=True), "v1 -> v2")
            self.assertEqual(c.post("/v1/score", json={}, headers=AUTH).json()["model"]["version"], "v2")
            r = c.post("/api/admin/models/pin", json={"version": "v1"}, headers=admin)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual((r.json()["pin"], r.json()["follow_current"]), ("v1", False))
            self.assertEqual(c.get("/v1/model", headers=AUTH).json()["active"]["version"], "v1")
            r = c.post("/api/admin/models/pin", json={"version": "2099-01-01"}, headers=admin)
            self.assertEqual(r.status_code, 422)
            self.assertEqual(c.put("/api/admin/config", json={"model_pin": "2099-01-01"}, headers=admin).status_code, 422)
            self.assertEqual(c.get("/v1/model", headers=AUTH).json()["pin"], "v1")
            r = c.post("/api/admin/models/pin", json={"version": ""}, headers=admin)
            self.assertEqual(r.json()["follow_current"], True)
            self.assertEqual(c.get("/v1/model", headers=AUTH).json()["active"]["version"], "v2")
            versions = c.get("/api/admin/models", headers=admin).json()
            self.assertEqual([v["version"] for v in versions["versions"]], ["v2", "v1"])
            self.assertTrue(versions["versions"][0]["is_current"])
            self.assertEqual(versions["pin"], "")
            # 新包坏了：加载失败，继续用旧的
            (self.s.models_dir / "v3").mkdir()
            (self.s.models_dir / "v3" / "bundle.json").write_text(json.dumps({"cols": ["KMID"], "model_files": [], "experiment": {}}),
                                                                    encoding="utf-8")
            (self.s.models_dir / "CURRENT").write_text("v3", encoding="utf-8")
            self.assertIsNone(self.app.state.models.check(force=True))
            m = c.get("/v1/model", headers=AUTH).json()
            self.assertEqual(m["active"]["version"], "v2")
            self.assertIn("v3", m["error"])
            self.assertEqual(c.post("/v1/score", json={}, headers=AUTH).status_code, 200)


class TestAdmin(ApiCase):
    def test_login_lockout_and_bad_tokens(self):
        with self._open() as c:
            bad = {"username": "admin", "password": "bad"}
            for _ in range(4):
                self.assertEqual(c.post("/api/admin/login", json=bad).status_code, 401)
            self.assertEqual(c.post("/api/admin/login", json={"username": "root", "password": "bad"}).status_code, 401)  # 换用户名另算
            r = c.post("/api/admin/login", json={"username": "admin", "password": "test-password"})
            self.assertEqual((r.status_code, r.json()["expires_in"], r.json()["username"]), (200, 43200, "admin"))
            for _ in range(5):                                                    # 连错 5 次
                c.post("/api/admin/login", json=bad)
            r = c.post("/api/admin/login", json={"username": "admin", "password": "test-password"})
            self.assertEqual(r.status_code, 429)                                  # 即使密码对也要等
            self.assertEqual((r.json()["detail"]["code"], "秒后重试" in r.json()["detail"]["message"]), ("too_many_attempts", True))
            for h, expected in (({}, "not_logged_in"), ({"Authorization": "Bearer abc.def.ghi"}, "invalid_token"), ({"X-API-Key": KEY}, "not_logged_in")):
                r = c.get("/api/admin/overview", headers=h)
                self.assertEqual((r.status_code, r.json()["detail"]["code"]), (401, expected), h)

    def test_admin_token_expiry_and_secret(self):
        from pool5d_service.app.auth import AdminAuth, JwtError, jwt_decode, jwt_encode

        def b64(obj) -> str:
            return base64.urlsafe_b64encode(json.dumps(obj, separators=(",", ":")).encode()).rstrip(b"=").decode()

        a = AdminAuth("admin", "pw", "s3cret", 1)
        token = a.issue_token()
        self.assertEqual(a.verify_token(token)["sub"], "admin")
        payload = jwt_decode(token, "s3cret")
        self.assertEqual((payload["role"], payload["exp"] - payload["iat"]), ("admin", 3600))
        h, b, s = token.split(".")
        with self.assertRaises(JwtError):
            jwt_decode(token, "other-secret")                                      # 用别的密钥验签
        for bad in (token[:-2] + "xx", token + ".x",
                    f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b}.{s}", f"{b64({'alg': 'HS384', 'typ': 'JWT'})}.{b}.{s}",
                    jwt_encode({"sub": "admin", "role": "admin"}, "other")):
            with self.assertRaises(JwtError):
                jwt_decode(bad, "s3cret")
        # 自己签的令牌能被自己验开（上面的反例才有意义）
        self.assertEqual(jwt_decode(jwt_encode({"sub": "x"}, "s3cret"), "s3cret")["sub"], "x")
        with self.assertRaises(HTTPException) as cm:                               # 角色不对
            a.verify_token(jwt_encode({"sub": "admin", "role": "user"}, "s3cret"))
        self.assertEqual((cm.exception.status_code, cm.exception.detail["code"]), (401, "invalid_token"))
        with self.assertRaises(HTTPException) as cm:                               # 过期
            a.verify_token(jwt_encode({"sub": "admin", "role": "admin", "exp": 1}, "s3cret"))
        self.assertEqual(cm.exception.detail, {"code": "token_expired", "message": "登录已过期，请重新登录"})

    def test_admin_disabled_without_password(self):
        from pool5d_service.app.main import create_app

        with TestClient(create_app(self.settings(admin_password=""))) as c:
            r = c.post("/api/admin/login", json={"username": "admin", "password": ""})
            self.assertEqual(r.status_code, 503)
            self.assertEqual(r.json()["detail"]["code"], "admin_disabled")
            self.assertIn("POOL5D_ADMIN_PASSWORD", r.json()["detail"]["message"])
            self.assertEqual(c.get("/api/admin/overview").status_code, 401)

    def test_overview_logs_and_selftest(self):
        from pool5d_service import __version__

        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            admin = self._admin(c)
            self.assertEqual(c.post("/v1/score", json={"instruments": ["600519.SH", "000001"]}, headers=AUTH).status_code, 200)
            c.post("/v1/score", json={"instruments": ["abc"]}, headers=AUTH)                # 422
            c.post("/v1/score", json={})                                                      # 401
            c.post("/v1/score", json={"instruments": ["abc"]}, headers={"X-API-Key": "p5d-nope"})   # 401（鉴权先于参数校验）
            time.sleep(1.6)                                                                   # 等写库线程落盘
            body = c.get("/api/admin/overview", headers=admin).json()
            self.assertEqual((body["requests_24h"]["total"], body["requests_24h"]["success"], body["requests_24h"]["client_errors"]),
                             (4, 1, 3))
            self.assertEqual(body["requests_1h"]["total"], 4)
            self.assertEqual((body["data"]["ready_date"], body["model"]["version"]), (DAY, "v1"))
            self.assertEqual(len(body["hourly_series"]), 1)
            self.assertEqual({t["name"]: t["count"] for t in body["top_keys"]}, {"tester": 2, "-": 2})
            self.assertEqual(body["service"]["version"], __version__)
            self.assertIsNotNone(body["system"]["disk"])
            logs = c.get("/api/admin/logs?status=error", headers=admin).json()["logs"]
            self.assertEqual(sorted(l["status_code"] for l in logs), [401, 401, 422])
            self.assertEqual(c.get("/api/admin/logs?status=ok", headers=admin).json()["logs"][0]["status_code"], 200)
            self.assertEqual(c.get("/api/admin/logs?status=422", headers=admin).json()["logs"][0]["endpoint"], "/v1/score")
            self.assertEqual(len(c.get("/api/admin/logs?date=2024-05-10", headers=admin).json()["logs"]), 1)
            self.assertEqual(c.get("/api/admin/logs?key_id=999999", headers=admin).json()["logs"], [])
            keys = c.get("/api/admin/keys", headers=admin).json()["keys"]
            self.assertEqual((keys[0]["name"], keys[0]["total_calls"], keys[0]["enabled"]), ("tester", 2, True))
            self.assertNotIn("key_hash", keys[0])
            usage = c.get(f"/api/admin/keys/{keys[0]['id']}/usage", headers=admin).json()
            self.assertEqual((usage["today_calls"], len(usage["recent_logs"])), (2, 2))
            self.assertEqual(c.get("/api/admin/keys/999999/usage", headers=admin).status_code, 404)
            st = c.post("/api/admin/selftest", headers=admin).json()
            names = {chk["name"]: chk["passed"] for chk in st["checks"]}
            self.assertEqual(names, {"模型包": True, "特征快照": True, "冒烟评分": True, "Mongo 连接": False, "Tushare 配置": False,
                                     "数据卷": True, "数据库": True, "流水线": True})
            self.assertFalse(st["passed"])
            self.assertEqual(st["summary"], "6/8 项通过")

    def test_key_management(self):
        with self._open() as c:
            admin = self._admin(c)
            r = c.post("/api/admin/keys", json={"name": "ta", "note": "TradingAgents-CN", "rate_limit_per_min": 30}, headers=admin)
            self.assertEqual(r.status_code, 200, r.text)
            created = r.json()
            self.assertEqual((len(created["plaintext"]), created["plaintext"][:4]), (36, "p5d-"))
            self.assertEqual(created["key"]["key_prefix"], created["plaintext"][:10])
            headers = {"X-API-Key": created["plaintext"]}
            self.assertEqual(c.get("/v1/model", headers=headers).status_code, 200)
            self.assertEqual(c.post("/api/admin/keys", json={"name": ""}, headers=admin).status_code, 422)
            self.assertEqual(c.post("/api/admin/keys", json={"name": "x", "rate_limit_per_min": 99999}, headers=admin).status_code, 422)
            kid = created["key"]["id"]
            r = c.patch(f"/api/admin/keys/{kid}", json={"enabled": False, "rate_limit_per_min": 5}, headers=admin)
            self.assertEqual((r.json()["key"]["enabled"], r.json()["key"]["rate_limit_per_min"]), (False, 5))
            self.assertEqual(c.get("/v1/model", headers=headers).status_code, 403)
            c.patch(f"/api/admin/keys/{kid}", json={"enabled": True}, headers=admin)
            self.assertEqual(c.get("/v1/model", headers=headers).status_code, 200)
            c.patch(f"/api/admin/keys/{kid}", json={"expires_days": 1}, headers=admin)
            self.assertEqual(c.get("/v1/model", headers=headers).status_code, 200)
            r = c.delete(f"/api/admin/keys/{kid}", headers=admin)
            self.assertTrue(r.json()["key"]["revoked"])
            self.assertEqual(c.get("/v1/model", headers=headers).status_code, 403)
            c.patch(f"/api/admin/keys/{kid}", json={"enabled": True}, headers=admin)          # 重新启用 = 取消吊销
            self.assertEqual(c.get("/v1/model", headers=headers).status_code, 200)
            self.assertEqual(c.patch("/api/admin/keys/999999", json={"enabled": False}, headers=admin).status_code, 404)
            self.assertEqual(c.delete("/api/admin/keys/999999", headers=admin).status_code, 404)
            self.assertEqual(len(c.get("/api/admin/keys", headers=admin).json()["keys"]), 1)

    def test_config_hot_reload(self):
        from pool5d_service.app.auth import BJT
        from pool5d_service.app.runtime_config import RuntimeConfig

        with self._open() as c:
            admin = self._admin(c)
            cfg = c.get("/api/admin/config", headers=admin).json()
            items = {item["key"]: item for item in cfg["config"]}
            self.assertEqual(items["pipeline_cron"]["value"], "0 17 * * mon-fri")
            self.assertEqual((items["sync_timeout_minutes"]["min"], items["sync_timeout_minutes"]["max"]), (5, 480))
            self.assertEqual(cfg["env"]["admin_password"], {"set": True})
            self.assertEqual(cfg["env"]["mongo_uri"], {"set": False})
            self.assertNotIn("test-password", json.dumps(cfg))
            self.assertNotIn("unit-test-secret", json.dumps(cfg))
            r = c.put("/api/admin/config", json={"pipeline_cron": "0 16 * * *", "sync_timeout_minutes": 30}, headers=admin)
            self.assertEqual((r.status_code, r.json()["applied"]), (200, ["pipeline_cron", "sync_timeout_minutes"]))
            self.assertEqual(self.app.state.cfg.get_int("sync_timeout_minutes"), 30)
            # 任一项不合法则整体不写
            r = c.put("/api/admin/config", json={"sync_timeout_minutes": 45, "retry_interval_minutes": 0, "nope": 1}, headers=admin)
            self.assertEqual((r.status_code, _code(r)), (422, "invalid_config"))
            self.assertEqual(sorted(r.json()["detail"]["errors"]), ["nope", "retry_interval_minutes"])
            self.assertEqual(self.app.state.cfg.get_int("sync_timeout_minutes"), 30)
            for bad in ({"pipeline_cron": "每天下午五点"}, {"data_expected_time": "25:00"}, {"max_instruments": "abc"},
                        {"retry_until": "24:00"}, {"model_pin": "x" * 100}):
                self.assertEqual(c.put("/api/admin/config", json=bad, headers=admin).status_code, 422, bad)
            # 小时不补零也行：存成标准的 HH:MM
            r = c.put("/api/admin/config", json={"retry_until": "9:00"}, headers=admin)
            self.assertEqual((r.status_code, self.app.state.cfg.get("retry_until")), (200, "09:00"))
            self.assertEqual(c.put("/api/admin/config", json={"retry_until": "23:30"}, headers=admin).status_code, 200)
            # 改完立即生效：调度器的下一次时间按新 cron 算
            sched = self.app.state.scheduler
            sched.tick(datetime(2024, 5, 10, 10, 0, tzinfo=BJT))
            self.assertEqual((sched.status()["cron"], sched.status()["next_run"]), ("0 16 * * *", "2024-05-10 16:00"))
            self.assertEqual(c.put("/api/admin/config", json={"pipeline_cron": "0 17 * * mon-fri", "sync_timeout_minutes": 90},
                                  headers=admin).status_code, 200)
            # 配置落在库里：重新加载后还在
            again = RuntimeConfig(self.app.state.session_factory)
            again.load()
            self.assertEqual(again.as_dict(), self.app.state.cfg.as_dict())

    def test_data_endpoints(self):
        with self._open() as c:
            admin = self._admin(c)
            data = c.get("/api/admin/data", headers=admin).json()
            self.assertEqual(data["ready_date"], DAY)
            self.assertEqual(data["snapshots"]["recent"][0], {"date": DAY, "n_rows": 8, "u2_size": 4, "pool_size": 4,
                                                              "built_at": "2024-05-10 18:05:00", "dataset": "test"})
            self.assertEqual((data["pipeline"]["running"], data["pipeline"]["last"], data["pipeline"]["runs"]), (False, None, []))
            sheet = c.get("/api/admin/data/scores?limit=2", headers=admin).json()
            self.assertEqual((sheet["date"], len(sheet["scores"]), sheet["total"]), (DAY, 2, 4))
            self.assertEqual(c.get("/api/admin/data/scores?date=2024-05-09", headers=admin).status_code, 404)
            self.assertEqual(c.get("/api/admin/pipeline/runs", headers=admin).json(), {"runs": []})
            self.assertIsInstance(c.get("/api/admin/pipeline/logs", headers=admin).json()["lines"], list)
            self.assertEqual(c.get("/api/admin/data").status_code, 401)


class TestMisc(ApiCase):
    def test_request_body_limit(self):
        self.s = self.settings(max_request_body_mb=1)
        with self._open() as c:
            add_api_key(self.app, raw=KEY)
            r = c.post("/v1/score", content=b"{\"note\": \"" + b"x" * (1024 * 1024 + 100) + b"\"}", headers=AUTH)
            self.assertEqual((r.status_code, _code(r)), (413, "too_large"))

    def test_admin_page_swagger_and_openapi(self):
        with self._open() as c:
            html = c.get("/admin/")
            self.assertEqual(html.status_code, 200)
            self.assertIn("<title>pool5d 评分服务控制台</title>", html.text)
            self.assertEqual(c.get("/static/vendor/swagger-ui-bundle.js").status_code, 200)
            self.assertEqual(c.get("/static/vendor/swagger-ui.css").status_code, 200)
            self.assertEqual(c.get("/api/docs").status_code, 200)
            spec = c.get("/api/openapi.json").json()
            for path in ("/v1/score", "/v1/score/async", "/v1/tasks/{task_id}", "/v1/scores/{date}", "/v1/status",
                         "/v1/model", "/healthz", "/readyz", "/api/admin/login", "/api/admin/selftest"):
                self.assertIn(path, spec["paths"])
            self.assertEqual(c.get("/static/vendor/nope.js").status_code, 404)

    def test_startup_requires_data_sources_when_pipeline_enabled(self):
        from pool5d_service.__main__ import main
        from pool5d_service.app.main import create_app
        from pool5d_service.app.settings import StartupConfigError, reset_settings

        with self.assertRaisesRegex(StartupConfigError, "POOL5D_MONGO_URI"):
            create_app(self.settings(pipeline_enabled=True))
        s = self.settings(pipeline_enabled=True, mongo_uri="mongodb://admin:<MONGODB_PASSWORD>@mongodb:27017/x", tushare_token="abc")
        with self.assertRaisesRegex(StartupConfigError, "占位符"):
            create_app(s)
        # 只做评分（不跑流水线）时不要求数据源
        create_app(self.settings())
        create_app(self.settings(pipeline_enabled=True, mongo_uri="mongodb://127.0.0.1:1/x", tushare_token="abc"))
        # 命令行入口：配置不全时给出提示并以 2 退出，而不是一段调用栈
        env = {k: str(v) for k, v in {"POOL5D_DATA_DIR": self.root / "cli-data", "POOL5D_INSTANCE_DIR": self.root / "cli-db",
                                       "POOL5D_LOG_DIR": self.root / "cli-logs", "POOL5D_MODELS_DIR": self.root / "cli-models"}.items()}
        with mock.patch.dict(os.environ, env, clear=False):
            reset_settings()
            try:
                self.assertEqual(main(["serve"]), 2)
                os.environ["POOL5D_PIPELINE_ENABLED"] = "false"
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["create-key", "--name", "cli"]), 0)
            finally:
                reset_settings()
        self.assertIn("已签发密钥「cli」", out.getvalue())
        self.assertIn("明文只显示这一次", out.getvalue())
        self.assertTrue((self.root / "cli-db" / "pool5d.db").is_file())


if __name__ == "__main__":
    unittest.main()
