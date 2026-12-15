"""运行时配置：类型换算、取值校验、原子写入、库内坏值回退默认。"""
from __future__ import annotations

import json
import unittest

from pool5d_service.app.db import init_db, make_engine, make_session_factory
from pool5d_service.app.db_models import RuntimeConfigRow, utcnow
from pool5d_service.app.runtime_config import SCHEMA, ConfigError, RuntimeConfig, coerce
from pool5d_service.tests.helpers import ServiceCase


class RuntimeConfigCase(ServiceCase):
    def setUp(self):
        super().setUp()
        self.engine = make_engine(self.root / "instance" / "cfg.db")
        self.addCleanup(self.engine.dispose)          # 清理按后进先出：先关库，再关日志、删目录
        init_db(self.engine)
        self.sessions = make_session_factory(self.engine)
        self.cfg = RuntimeConfig(self.sessions)

    def put_raw(self, key: str, text: str) -> None:
        """绕过校验直接往库里写一行（模拟旧版本留下的坏值）。"""
        session = self.sessions()
        try:
            session.add(RuntimeConfigRow(key=key, value=text, updated_at=utcnow().replace(tzinfo=None)))
            session.commit()
        finally:
            session.close()

    def rows(self) -> dict[str, str]:
        session = self.sessions()
        try:
            return {r.key: r.value for r in session.query(RuntimeConfigRow).all()}
        finally:
            session.close()


class TestCoerce(unittest.TestCase):
    def test_int(self):
        self.assertEqual(coerce("retry_interval_minutes", 5), 5)
        self.assertEqual(coerce("retry_interval_minutes", "5"), 5)
        self.assertEqual(coerce("retry_interval_minutes", " 15 "), 15)
        self.assertEqual(coerce("retry_interval_minutes", 15.0), 15)                 # JSON 里的 15.0
        for bad in ("abc", "", "5.5", 5.5, None, True, False, [5]):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as cm:
                coerce("retry_interval_minutes", bad)
            self.assertEqual(str(cm.exception), "必须是整数")

    def test_int_range_inclusive(self):
        self.assertEqual(coerce("retry_interval_minutes", 1), 1)
        self.assertEqual(coerce("retry_interval_minutes", 120), 120)
        self.assertEqual(coerce("default_topk", 0), 0)
        for bad in (0, 121, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as cm:
                coerce("retry_interval_minutes", bad)
            self.assertEqual(str(cm.exception), "必须在 1~120 之间")

    def test_bool(self):
        for raw, want in ((True, True), (False, False), ("true", True), ("1", True), ("yes", True), ("ON", True),
                          (" True ", True), ("false", False), ("0", False), ("no", False), ("off", False), ("", False)):
            with self.subTest(raw=raw):
                self.assertIs(coerce("reconcile_mongo", raw), want)
        for bad in ("maybe", "2", "y", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as cm:
                coerce("reconcile_mongo", bad)
            self.assertEqual(str(cm.exception), "必须是 true / false")

    def test_time(self):
        for raw, want in (("18:00", "18:00"), (" 9:05 ", "09:05"), ("9:5", "09:05"), ("18:0", "18:00"), ("0:0", "00:00"),
                          ("00:00", "00:00"), ("23:59", "23:59")):
            with self.subTest(raw=raw):
                self.assertEqual(coerce("data_expected_time", raw), want)       # 统一存成 HH:MM
        for bad in ("24:00", "12:60", "23:60", "0:75"):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as cm:
                coerce("data_expected_time", bad)
            self.assertEqual(str(cm.exception), "时间格式应为 HH:MM（00:00~23:59）")
        for bad in ("abc", "12", "12:30:00", "", None, "123:00", "-1:00", "9", "18-00"):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as cm:
                coerce("data_expected_time", bad)
            self.assertEqual(str(cm.exception), "时间格式应为 HH:MM")

    def test_cron(self):
        self.assertEqual(coerce("pipeline_cron", " 0 18 * * * "), "0 18 * * *")
        with self.assertRaises(ValueError) as cm:
            coerce("pipeline_cron", "every day")
        self.assertIn("cron 表达式必须是 5 个字段", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            coerce("pipeline_cron", "70 18 * * *")
        self.assertIn("取值超出范围", str(cm.exception))

    def test_str_max_len(self):
        self.assertEqual(coerce("model_pin", ""), "")
        self.assertEqual(coerce("model_pin", " 2026-12-10 "), "2026-12-10")
        self.assertEqual(coerce("model_pin", "x" * 64), "x" * 64)
        with self.assertRaises(ValueError) as cm:
            coerce("model_pin", "x" * 65)
        self.assertEqual(str(cm.exception), "长度不能超过 64 个字符")


class TestRuntimeConfig(RuntimeConfigCase):
    def test_defaults(self):
        self.cfg.load()
        self.assertEqual(self.cfg.as_dict(), {k: s["default"] for k, s in SCHEMA.items()})
        for key, spec in SCHEMA.items():
            with self.subTest(key=key):
                v = self.cfg.get(key)
                if spec["type"] == "int":
                    self.assertIsInstance(v, int)
                elif spec["type"] == "bool":
                    self.assertIsInstance(v, bool)
                else:
                    self.assertIsInstance(v, str)
        self.assertEqual(self.cfg.get_int("wait_seconds_max"), 120)
        self.assertTrue(self.cfg.get_bool("reconcile_mongo"))

    def test_set_many_coerces_and_persists(self):
        self.cfg.set_many({"retry_interval_minutes": "15", "reconcile_mongo": "false", "default_topk": 7.0,
                           "pipeline_cron": "0 18 * * *", "model_pin": "2026-12-10"})
        self.assertEqual((self.cfg.get_int("retry_interval_minutes"), self.cfg.get("reconcile_mongo"),
                          self.cfg.get_int("default_topk"), self.cfg.get("pipeline_cron"), self.cfg.get("model_pin")),
                         (15, False, 7, "0 18 * * *", "2026-12-10"))
        self.assertEqual(self.rows(), {"retry_interval_minutes": "15", "reconcile_mongo": "false", "default_topk": "7",
                                       "pipeline_cron": json.dumps("0 18 * * *"), "model_pin": json.dumps("2026-12-10")})
        reloaded = RuntimeConfig(self.sessions)                    # 另一个实例（相当于重启）：类型原样读回
        reloaded.load()
        self.assertEqual(reloaded.as_dict(), self.cfg.as_dict())
        self.assertIs(reloaded.get("reconcile_mongo"), False)
        self.assertIsInstance(reloaded.get_int("retry_interval_minutes"), int)

    def test_set_many_twice_updates_the_same_row(self):
        self.cfg.set_many({"default_topk": 3})
        self.cfg.set_many({"default_topk": 8})
        self.assertEqual((self.cfg.get_int("default_topk"), self.rows()), (8, {"default_topk": "8"}))

    def test_set_many_is_atomic(self):
        self.cfg.load()
        with self.assertRaises(ConfigError) as cm:
            self.cfg.set_many({"retry_interval_minutes": 20, "sync_timeout_minutes": 999, "pipeline_cron": "nope",
                               "data_expected_time": "25:00"})
        self.assertEqual(cm.exception.errors, {"sync_timeout_minutes": "必须在 5~480 之间",
                                               "pipeline_cron": "cron 表达式必须是 5 个字段：分 时 日 月 周",
                                               "data_expected_time": "时间格式应为 HH:MM（00:00~23:59）"})
        self.assertIsInstance(cm.exception, ValueError)
        self.assertEqual(json.loads(str(cm.exception)), cm.exception.errors)      # 文本也是结构化的
        self.assertEqual((self.cfg.get_int("retry_interval_minutes"), self.rows()), (10, {}))   # 一项都没写

    def test_unknown_key_rejects_the_whole_batch(self):
        with self.assertRaises(ConfigError) as cm:
            self.cfg.set_many({"default_topk": 1, "nope": 1})
        self.assertEqual(cm.exception.errors, {"nope": "未知的配置项"})
        self.assertEqual(self.rows(), {})

    def test_load_falls_back_on_bad_stored_values(self):
        self.put_raw("retry_interval_minutes", json.dumps("abc"))
        self.put_raw("sync_timeout_minutes", json.dumps(999))
        self.put_raw("data_expected_time", json.dumps("25:00"))
        self.put_raw("pipeline_cron", "{not json")
        self.put_raw("reconcile_mongo", json.dumps(True))
        with self.assertLogs("pool5d_service.runtime_config", "WARNING") as cm:
            self.cfg.load()
        self.assertEqual([r.getMessage().split("的库内值无效")[0].split()[-1] for r in cm.records],
                         ["pipeline_cron", "data_expected_time", "retry_interval_minutes", "sync_timeout_minutes"])
        for key in ("retry_interval_minutes", "sync_timeout_minutes", "data_expected_time", "pipeline_cron"):
            self.assertEqual(self.cfg.get(key), SCHEMA[key]["default"], key)
        self.assertIs(self.cfg.get("reconcile_mongo"), True)       # 合法的那一行照常生效

    def test_load_overrides(self):
        self.cfg.set_many({"retry_interval_minutes": 20})
        self.cfg.load({"retry_interval_minutes": 3, "data_expected_time": "19:30", "not_a_key": 1})
        self.assertEqual((self.cfg.get_int("retry_interval_minutes"), self.cfg.get("data_expected_time")), (3, "19:30"))
        with self.assertRaises(ValueError):
            self.cfg.load({"retry_interval_minutes": 0})
        self.assertEqual(self.cfg.get_int("retry_interval_minutes"), 3)       # 整体校验失败：内存里的值不变
        self.assertEqual(self.cfg.set_many({"retry_interval_minutes": 30}) or self.cfg.get_int("retry_interval_minutes"), 30)
        self.assertEqual(self.rows()["retry_interval_minutes"], "30")        # set_many 写库不受 overrides 影响

    def test_snapshot(self):
        self.cfg.set_many({"default_topk": 4})
        snap = self.cfg.snapshot()
        self.assertEqual(list(snap), list(SCHEMA))
        self.assertEqual(snap["default_topk"], {"value": 4, "default": 0, "type": "int", "desc": SCHEMA["default_topk"]["desc"],
                                                "min": 0, "max": 50})
        self.assertEqual(snap["model_pin"]["max_len"], 64)
        self.assertEqual(snap["reconcile_mongo"]["type"], "bool")
        self.assertNotIn("min", snap["reconcile_mongo"])
        self.assertEqual(snap["pipeline_cron"]["value"], "0 17 * * mon-fri")

    def test_canonical_time_is_stored(self):
        self.cfg = RuntimeConfig(self.sessions)
        self.cfg.set_many({"data_expected_time": "9:05", "retry_until": "0:00"})
        self.assertEqual(self.cfg.get("data_expected_time"), "09:05")
        self.assertEqual(self.rows(), {"data_expected_time": '"09:05"', "retry_until": '"00:00"'})

    def test_bad_values_survive_a_later_load_until_fixed(self):
        self.put_raw("default_topk", json.dumps(500))
        self.cfg.load()
        self.assertEqual(self.cfg.get_int("default_topk"), 0)
        self.cfg.set_many({"default_topk": 5})                   # 后台改一次就把坏值覆盖掉
        other = RuntimeConfig(self.sessions)
        other.load()
        self.assertEqual(other.get_int("default_topk"), 5)


if __name__ == "__main__":
    unittest.main()
