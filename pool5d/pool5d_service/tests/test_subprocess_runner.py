"""流水线子进程管理（app/pipeline_runner.py）：拉起、日志、结果判定、超时与终止。

子进程换成一段小脚本，不跑真的流水线（真的流水线见 test_pipeline_runner.py）。
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

from pool5d_service.app import pipeline_runner
from pool5d_service.app.db import init_db, make_engine, make_session_factory
from pool5d_service.app.pipeline_runner import PipelineRunner
from pool5d_service.app.settings import PROJECT_ROOT, REPO_ROOT
from pool5d_service.tests.helpers import ServiceCase

# 每段脚本的前置：按 pipeline.runner 的 Progress 的写法更新 state/last_run.json
# （最终结果里 ready_date / target_date / duration_s 既写在顶层、也在 result 里）
PREAMBLE = """import json, os, pathlib, sys, time
DATA = pathlib.Path(os.environ["POOL5D_DATA_DIR"])
STATE = DATA / "state" / "last_run.json"
RUN_ID = os.environ["P5D_TEST_RUN_ID"]
NOW = "2024-05-10 18:00:01"
DATA_ = {"run_id": RUN_ID, "trigger": "manual", "status": "running", "stage": "start", "message": "",
         "started_at": "2024-05-10 18:00:00", "updated_at": NOW}
def write():
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(DATA_), encoding="utf-8")
def progress(stage, message=""):
    DATA_.update(status="running", stage=stage, message=message, updated_at=NOW)
    write()
def finish(status, result, message=""):
    DATA_.update(status=status, stage="done", message=message, updated_at=NOW, finished_at=NOW,
                 ready_date=result.get("ready_date"), target_date=result.get("target_date", ""),
                 duration_s=result["duration_s"], result=result)
    write()
"""

# 正常跑完：先写"进行中"，再写最终结果
OK = """progress("dataset")
print("hello from pipeline", flush=True)
finish("succeeded", {"status": "succeeded", "ready_date": "2024-05-10", "target_date": "2024-05-10", "duration_s": 1.5,
                     "sizes": {"pool": 2, "u2": 3, "u3": 4}, "snapshots": ["2024-05-10"]})
"""
# 写完进度后等一个"放行"文件（测试断言完实时状态再放行），最多等 60 秒
WAIT = """progress("dataset", "重建数据集")
release = DATA / "release"
for _ in range(1200):
    if release.exists():
        break
    time.sleep(0.05)
finish("succeeded", {"status": "succeeded", "duration_s": 0.2})
"""
NO_RESULT = """print("exiting without result", flush=True)
sys.exit({code})
"""
SLEEP = """time.sleep(120)
finish("succeeded", {"status": "succeeded", "duration_s": 1.0})
"""
ENV = """import json, os
keys = ("POOL5D_DATA_DIR", "POOL5D_PIPELINE_WORKERS", "POOL5D_PIPELINE_HISTORY_DAYS", "POOL5D_SNAPSHOT_RECOMPUTE_DAYS",
        "POOL5D_SNAPSHOT_KEEP_DAYS", "POOL5D_POOL_CONFIG", "JOBLIB_TEMP_FOLDER", "PYTHONUNBUFFERED")
env = {k: os.environ.get(k) for k in keys}
print(json.dumps(env | {"cwd": os.getcwd(), "pythonpath": os.environ["PYTHONPATH"]}), flush=True)
"""
# 与 pipeline.runner.run_sync 的失败分支一致：error 在 result 里，顶层 message 也是它
FAILED = """result = {"status": "failed", "error": "KeyError: n_stocks", "duration_s": 0.5}
result.setdefault("ready_date", None)
finish("failed", result, result["error"])
sys.exit(1)
"""
# 与 run_sync 的 NotReady 分支一致
NOT_READY = """result = {"status": "not_ready", "message": "daily_basic 还没发布", "target_date": "2024-05-10", "duration_s": 2.0}
result.setdefault("ready_date", "2024-05-09")
finish("not_ready", result, result["message"])
sys.exit(4)
"""


def _alive(pid: int) -> bool:
    if pipeline_runner.os.name == "posix":
        try:
            pipeline_runner.os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, timeout=30).stdout
    return f'"{pid}"'.encode() in out


class FakeCfg:
    def __init__(self):
        self.values = {"sync_timeout_minutes": 90}

    def get_int(self, key: str) -> int:
        return self.values[key]


class RunnerCase(ServiceCase):
    def setUp(self):
        super().setUp()
        self.s = self.settings()
        self.engine = make_engine(self.s.db_path)
        self.addCleanup(self.engine.dispose)
        init_db(self.engine)
        self.sessions = make_session_factory(self.engine)
        self.cfg = FakeCfg()
        self.finished: list[dict] = []
        self.runner = PipelineRunner(self.s, self.cfg, self.sessions, on_finished=self.finished.append)

    def start(self, script: str, run_id: str, trigger: str = "manual", force: bool = False,
              runner: PipelineRunner | None = None) -> dict:
        """启动一次"流水线"，但子进程执行的是 script。脚本经 base64 传递，避开命令行里的引号与换行问题。"""
        runner = runner or self.runner
        code = "import base64,os,sys;os.environ['P5D_TEST_RUN_ID']=sys.argv[2];exec(base64.b64decode(sys.argv[1]).decode())"
        b64 = base64.b64encode((PREAMBLE + textwrap.dedent(script)).encode()).decode()
        with mock.patch.object(PipelineRunner, "_command", lambda _self, _t, _f: [sys.executable, "-c", code, b64, run_id]):
            info = runner.start(trigger, force=force)
        self.addCleanup(runner.shutdown, 0)                # 断言失败时也别留下子进程
        return info

    def wait_done(self, run_id: str, timeout: float = 30.0, runner: PipelineRunner | None = None) -> dict:
        runner = runner or self.runner
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            last = runner.status()["last"]
            if last is not None and last["run_id"] == run_id:
                return last
            time.sleep(0.02)
        self.fail(f"流水线 {run_id} 没有在 {timeout:.0f} 秒内结束")

    def wait_until(self, cond, timeout: float = 30.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return
            time.sleep(0.02)
        self.fail("条件在 30 秒内没有成立")


class TestPipelineRunner(RunnerCase):
    def test_status_before_any_run(self):
        self.assertEqual(self.runner.status(), {"running": False, "current": None, "last": None, "history": []})
        self.assertEqual((self.runner.runs(), self.runner.tail(), self.runner.is_running()), ([], [], False))
        self.runner.shutdown(0)                            # 没有子进程时什么都不做

    def test_successful_run(self):
        info = self.start(OK, "sub-1")
        self.assertEqual(sorted(info), sorted(["force", "pid", "run_id", "started_at", "stage", "trigger"]))
        self.assertEqual((info["trigger"], info["force"], info["stage"]), ("manual", False, "starting"))
        last = self.wait_done(info["run_id"])
        self.assertEqual({k: last[k] for k in ("run_id", "trigger", "status", "exit_code", "stage", "ready_date", "target_date",
                                               "message", "error", "duration_s")},
                         {"run_id": info["run_id"], "trigger": "manual", "status": "succeeded", "exit_code": 0, "stage": "done",
                          "ready_date": "2024-05-10", "target_date": "2024-05-10", "message": "", "error": "",
                          "duration_s": 1.5})
        self.assertRegex(last["finished_at"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
        self.assertEqual((last["summary"]["sizes"], last["summary"]["snapshots"]), ({"pool": 2, "u2": 3, "u3": 4}, ["2024-05-10"]))
        self.assertEqual(self.finished, [last])
        st = self.runner.status()
        self.assertEqual((st["running"], st["last"] is last, len(st["history"])), (False, True, 1))
        self.assertEqual((st["current"]["run_id"], st["current"]["stage"]), (info["run_id"], "done"))
        self.assertIsNone(st["current"]["elapsed_s"])
        self.assertFalse(self.runner.is_running())
        runs = self.runner.runs()
        self.assertEqual(len(runs), 1)
        self.assertEqual({k: runs[0][k] for k in ("id", "trigger", "status", "ready_date", "target_date", "error", "duration_s")},
                         {"id": info["run_id"], "trigger": "manual", "status": "succeeded", "ready_date": "2024-05-10",
                          "target_date": "2024-05-10", "error": None, "duration_s": 1.5})
        self.assertEqual(runs[0]["started_at"], info["started_at"].replace(" ", "T"))      # 库里存的是本地时间
        self.assertIn("hello from pipeline", self.runner.tail())
        self.assertEqual(self.runner.tail(1), ["hello from pipeline"])

    def test_live_progress_while_running(self):
        info = self.start(WAIT, "sub-2", trigger="cron")
        self.assertEqual(info["trigger"], "cron")
        self.wait_until(lambda: self.runner.status()["current"]["stage"] == "dataset")
        st = self.runner.status()
        self.assertTrue(st["running"])
        self.assertTrue(self.runner.is_running())
        self.assertEqual((st["current"]["stage"], st["current"]["message"]), ("dataset", "重建数据集"))
        self.assertIsInstance(st["current"]["elapsed_s"], float)
        for key in ("prev_run_id", "_t0"):
            self.assertNotIn(key, st["current"])
        self.assertIsNone(self.runner.start("manual"))    # 已有一次在跑
        self.assertEqual(self.finished, [])
        (self.s.data_dir / "release").touch()
        self.assertEqual(self.wait_done(info["run_id"])["status"], "succeeded")
        self.assertEqual([r["trigger"] for r in self.runner.runs()], ["cron"])

    def test_exit_code_without_result_file(self):
        # 退出码 0 但没有落结果文件：不能当成成功
        info = self.start(NO_RESULT.format(code=0), "sub-3")
        last = self.wait_done(info["run_id"])
        self.assertEqual((last["status"], last["error"], last["exit_code"]), ("failed", "没有读到流水线结果，详见日志", 0))
        self.assertEqual(last["stage"], "starting")
        for i, (code, status) in enumerate(((1, "failed"), (3, "busy"), (4, "not_ready"), (7, "failed"))):
            info = self.start(NO_RESULT.format(code=code), f"sub-4-{i}")
            last = self.wait_done(info["run_id"])
            self.assertEqual((last["status"], last["exit_code"]), (status, code))
        self.assertIn("exiting without result", self.runner.tail())
        self.assertEqual(sorted(r["status"] for r in self.runner.runs()), ["busy", "failed", "failed", "failed", "not_ready"])

    def test_result_file_is_more_specific_than_the_exit_code(self):
        info = self.start(NOT_READY, "sub-5")
        last = self.wait_done(info["run_id"])
        # stage 是子进程落盘的最终值（finish 一律写成 done）；ready_date 取自 state.json 里的上一就绪日
        self.assertEqual((last["status"], last["stage"], last["message"], last["target_date"], last["ready_date"], last["exit_code"]),
                         ("not_ready", "done", "daily_basic 还没发布", "2024-05-10", "2024-05-09", 4))

    def test_stale_result_file_is_not_mistaken_for_this_run(self):
        # 上一次的结果文件还在：这一次什么都没写就退出了，不能把旧结果算到这次头上
        info = self.start(OK, "sub-6")
        self.assertEqual(self.wait_done(info["run_id"])["status"], "succeeded")
        info = self.start(NO_RESULT.format(code=0), "sub-6")      # 连 run_id 都相同的"旧文件"
        last = self.wait_done(info["run_id"])
        self.assertEqual((last["status"], last["ready_date"]), ("failed", None))
        self.assertEqual(self.finished[-1], last)

    def test_failed_run_reports_the_pipeline_error(self):
        info = self.start(FAILED, "sub-7")
        last = self.wait_done(info["run_id"])
        self.assertEqual((last["status"], last["stage"], last["error"]), ("failed", "done", "KeyError: n_stocks"))
        self.assertEqual(self.runner.runs()[0]["error"], "KeyError: n_stocks")

    def test_timeout_kills_the_subprocess(self):
        self.cfg.values["sync_timeout_minutes"] = 0
        info = self.start(SLEEP, "sub-8")
        last = self.wait_done(info["run_id"])
        self.assertEqual((last["status"], last["error"], last["exit_code"]), ("timeout", "超过 0 分钟仍未结束，已终止", None))
        self.assertFalse(self.runner.is_running())
        self.assertFalse(_alive(info["pid"]))

    def test_shutdown_kills_the_process_tree(self):
        info = self.start(SLEEP, "sub-9")
        self.wait_until(self.runner.is_running)
        self.runner.shutdown(grace=0)
        last = self.wait_done(info["run_id"])
        self.assertEqual(last["status"], "failed")
        self.assertNotEqual(last["exit_code"], 0)
        self.assertFalse(_alive(info["pid"]))
        self.runner.shutdown(grace=0)                      # 再调一次无害

    def test_command_line(self):
        self.assertEqual(self.runner._command("cron", False),
                         [sys.executable, "-m", "pool5d_service.pipeline", "sync", "--trigger", "cron", "--json"])
        self.assertEqual(self.runner._command("manual", True), self.runner._command("manual", False) + ["--force"])

    def test_log_file_and_rotation(self):
        log = self.s.log_dir / "pipeline.log"
        log.write_bytes(b"x" * 50 + bytes([10]))           # 一行没有换行符结尾的旧内容
        with mock.patch.object(pipeline_runner, "LOG_MAX_BYTES", 100):
            info = self.start(ENV, "sub-10")               # 没超过阈值：接着写，不轮转
            self.wait_done(info["run_id"])
            self.assertFalse((self.s.log_dir / "pipeline.log.1").exists())
            self.assertEqual(len(self.runner.tail()), 2)   # 旧内容那一行 + 这次的输出
            log.write_bytes(b"x" * 150 + log.read_bytes())  # 超过阈值：下一次启动前把旧日志挪走
            info = self.start(ENV, "sub-11")
            self.wait_done(info["run_id"])
        self.assertTrue((self.s.log_dir / "pipeline.log.1").read_bytes().startswith(b"x" * 150))
        self.assertEqual(len(self.runner.tail()), 1)       # 新日志里只有这一次的输出
        self.assertEqual(json.loads(self.runner.tail()[0])["cwd"], str(PROJECT_ROOT))

    def test_tail_when_there_is_no_log(self):
        self.assertEqual(self.runner.tail(), [])

    def test_environment_passed_to_the_subprocess(self):
        info = self.start(ENV, "sub-12")
        self.wait_done(info["run_id"])
        env = json.loads(self.runner.tail()[-1])
        self.assertEqual({k: env[k] for k in ("POOL5D_DATA_DIR", "POOL5D_PIPELINE_WORKERS", "POOL5D_PIPELINE_HISTORY_DAYS",
                                              "POOL5D_SNAPSHOT_RECOMPUTE_DAYS", "POOL5D_SNAPSHOT_KEEP_DAYS", "POOL5D_POOL_CONFIG",
                                              "PYTHONUNBUFFERED")},
                         {"POOL5D_DATA_DIR": str(self.s.data_dir), "POOL5D_PIPELINE_WORKERS": "4",
                          "POOL5D_PIPELINE_HISTORY_DAYS": "365", "POOL5D_SNAPSHOT_RECOMPUTE_DAYS": "3",
                          "POOL5D_SNAPSHOT_KEEP_DAYS": "120", "POOL5D_POOL_CONFIG": "", "PYTHONUNBUFFERED": "1"})
        self.assertEqual(Path(env["JOBLIB_TEMP_FOLDER"]), self.s.data_dir / "tmp")
        self.assertTrue((self.s.data_dir / "tmp").is_dir())
        self.assertEqual(env["cwd"], str(PROJECT_ROOT))
        for p in (str(PROJECT_ROOT), str(REPO_ROOT)):
            self.assertIn(p, env["pythonpath"].split(pipeline_runner.os.pathsep))

    def test_history_write_failure_does_not_lose_the_result(self):
        def broken_session_factory():
            raise RuntimeError("db down")

        runner = PipelineRunner(self.s, self.cfg, broken_session_factory, on_finished=self.finished.append)
        info = self.start(OK, "sub-13", runner=runner)
        with self.assertLogs("pool5d_service.pipeline_runner", "ERROR") as cm:
            self.assertEqual(self.wait_done(info["run_id"], runner=runner)["status"], "succeeded")
        self.assertTrue(any("写流水线运行记录失败" in r.getMessage() for r in cm.records))
        self.assertEqual(len(self.finished), 1)
        self.assertEqual(runner.status()["last"]["status"], "succeeded")

    def test_callback_failure_is_logged(self):
        runner = PipelineRunner(self.s, self.cfg, self.sessions, on_finished=mock.Mock(side_effect=RuntimeError("callback")))
        info = self.start(OK, "sub-14", runner=runner)
        with self.assertLogs("pool5d_service.pipeline_runner", "ERROR") as cm:
            self.assertEqual(self.wait_done(info["run_id"], runner=runner)["status"], "succeeded")
        self.assertTrue(any("流水线结束回调失败" in r.getMessage() for r in cm.records))
        self.assertEqual(len(runner.runs()), 1)

    def test_sequential_runs_are_all_recorded(self):
        ids = []
        for i in range(2):
            info = self.start(OK, f"sub-{15 + i}")
            self.assertEqual(self.wait_done(info["run_id"])["status"], "succeeded")
            ids.append(info["run_id"])
        self.assertEqual(sorted(r["id"] for r in self.runner.runs()), sorted(ids))
        self.assertEqual(len(self.runner.status()["history"]), 2)
        self.assertEqual(self.runner.tail().count("hello from pipeline"), 2)


if __name__ == "__main__":
    unittest.main()
