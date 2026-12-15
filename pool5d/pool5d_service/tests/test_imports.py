"""API 进程不得导入 qlib / torch / mlflow。

这三个一导入就是好几秒的启动时间（mlflow 还会带起一大串依赖），而评分只需要快照 + 模型包；数据侧的 qlib 只在流水线
子进程里用。在子进程里实测：导入全部 API 模块、完整走一次评分请求，再看 sys.modules；顺带检查两个命令行入口。
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest

from pool5d_service.tests.helpers import PROJECT_ROOT

HEAVY = ("qlib", "torch", "mlflow")


def run_python(args: list[str], timeout: float = 300.0) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("POOL5D_")}
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT.parent), env.get("PYTHONPATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run([sys.executable, *args], cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def heavy_line(out: str) -> str:
    lines = [line for line in out.splitlines() if line.startswith("HEAVY=")]
    return lines[0] if lines else ""


SCORE_SCRIPT = textwrap.dedent('''
    import sys, tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        from pool5d_service.app.settings import Settings
        from pool5d_service.tests.helpers import write_bundle, write_snapshot, write_state
        from pool5d_service.app.main import create_app
        from pool5d_service.app.auth import generate_api_key, hash_key
        from pool5d_service.app.db_models import ApiKey
        from fastapi.testclient import TestClient
        s = Settings(_env_file=None, env="test", data_dir=root / "data", instance_dir=root / "instance", log_dir=root / "logs",
                     models_dir=root / "models", admin_password="pw", jwt_secret="s", log_level="ERROR", pipeline_enabled=False,
                     mongo_uri="", mongo_env_file="", tushare_token="", tushare_env_file="")
        s.ensure_dirs()
        write_bundle(s.models_dir, "v1")
        write_state(s.data_dir, ["2024-05-09", "2024-05-10"])
        write_snapshot(s.data_dir, "2024-05-10")
        app = create_app(s)
        with TestClient(app) as c:                     # 进入 with 才会跑 lifespan（加载模型、建密钥缓存）
            plaintext, key_hash, prefix = generate_api_key()
            session = app.state.session_factory()
            session.add(ApiKey(key_hash=key_hash, key_prefix=prefix, name="t", enabled=True, rate_limit_per_min=0,
                               daily_quota=0, expires_at=None))
            session.commit()
            session.close()
            app.state.key_cache.reload()
            r = c.post("/v1/score", json={"instruments": ["600519.SH", "000001", "300750.SZ"]}, headers={"X-API-Key": plaintext})
            print("STATUS=%d" % r.status_code)
            print("N=%d" % len(r.json().get("scores", [])))
            print("SKIPPED=%d" % len(r.json().get("skipped", [])))
            print("MODEL=" + c.get("/v1/model", headers={"X-API-Key": plaintext}).json()["current"])
        for name in ("qlib", "torch", "mlflow"):
            assert name not in sys.modules, name
    print("HEAVY=" + ",".join(m for m in ("qlib", "torch", "mlflow") if m in sys.modules))
''')


class TestApiProcessNeverImportsHeavyPackages(unittest.TestCase):
    def test_importing_every_api_module(self):
        code = ("import sys\n"
                "import pool5d_service.__main__\n"
                "import pool5d_service.app.main\n"
                "print('HEAVY=' + ','.join(m for m in ('qlib', 'torch', 'mlflow') if m in sys.modules))\n")
        r = run_python(["-c", code])
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertEqual(heavy_line(r.stdout), "HEAVY=")

    def test_full_scoring_request(self):
        r = run_python(["-c", SCORE_SCRIPT])
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertNotIn("Traceback", r.stderr)
        for line in ("STATUS=200", "N=3", "SKIPPED=0", "MODEL=v1", "HEAVY="):
            self.assertIn(line, r.stdout.splitlines(), (line, r.stdout[-500:], r.stderr[-1500:]))

    def test_heavy_packages_are_available_to_the_pipeline_process(self):
        # 反过来：同一套依赖里 qlib 是装了的（否则流水线跑不了），只是 API 进程不去碰它
        r = run_python(["-c", "import qlib, sys; print('QLIB=' + ('yes' if 'qlib' in sys.modules else 'no'))"])
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertIn("QLIB=yes", r.stdout)

    def test_command_line_help(self):
        for module, word in (("pool5d_service", "create-key"), ("pool5d_service.pipeline", "sync")):
            with self.subTest(module=module):
                r = run_python(["-m", module, "--help"])
                self.assertEqual(r.returncode, 0, r.stderr[-3000:])
                self.assertIn("usage:", r.stdout)
                self.assertIn(word, r.stdout)
                self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
