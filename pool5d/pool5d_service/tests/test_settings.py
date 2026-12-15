"""服务配置（Settings）：Mongo 连接串与 Tushare token 的来源优先级、脱敏展示、启动自检、环境变量与 .env 读取。

测试里先把环境中的 POOL5D_* 变量清掉（并在结束时恢复），保证测的是传进去的参数。
"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from pool5d_service.app import settings as settings_mod
from pool5d_service.app.settings import (
    DEFAULT_MODELS_DIR, PROJECT_ROOT, REPO_ROOT, SECRET_FIELDS, SERVICE_DIR, Settings, get_settings, parse_env_file,
    reset_settings,
)
from pool5d_service.tests.helpers import ServiceCase

# 把所有"从别处取密钥"的开关关掉，只留显式传入的参数
BASE = dict(_env_file=None, admin_password="pw-not-a-secret", jwt_secret="", mongo_uri="", mongo_env_file="",
            mongo_host="127.0.0.1", mongo_port=27017, mongo_username="", mongo_password="", mongo_uri_rewrite="",
            tushare_token="", tushare_env_file="")
MONGO_URI = "mongodb://admin:file-pw@mongodb:27017/tradingagentscn?authSource=admin"
# 名字里带 token / uri 但不是密钥的项：一个是变量名，一个是"容器地址=宿主机地址"的替换表
NON_SECRET = ("tushare_token_key", "mongo_uri_rewrite")


class SettingsCase(ServiceCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.upper().startswith("POOL5D_")},
                                  clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make(self, **overrides) -> Settings:
        return Settings(**{**BASE, **overrides})

    def env_file(self, text: str, name: str = "other.env") -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path


class TestEnvFile(SettingsCase):
    def test_parse(self):
        path = self.env_file(
            "# 注释\n"
            "\n"
            "MONGODB_URL=mongodb://u:p@mongo:27017/db\n"
            "TUSHARE_TOKEN='tok-from-file'\n"
            'QUOTED="a=b"\n'
            "SPACED =  spaced   \n"
            "EMPTY=\n"
            "LITERAL=${HOME}\n"
            "NO_EQUALS_SIGN\n"
            "   # indented comment\n"
        )
        self.assertEqual(parse_env_file(path), {
            "MONGODB_URL": "mongodb://u:p@mongo:27017/db", "TUSHARE_TOKEN": "tok-from-file", "QUOTED": "a=b",
            "SPACED": "spaced", "EMPTY": "", "LITERAL": "${HOME}",
        })

    def test_missing_file_and_directory(self):
        self.assertEqual(parse_env_file(self.root / "nope.env"), {})
        self.assertEqual(parse_env_file(self.root), {})


class TestMongoUri(SettingsCase):
    def test_nothing_configured(self):
        self.assertEqual(self.make().resolve_mongo_uri(), "")

    def test_components(self):
        s = self.make(mongo_host="mongodb", mongo_port=27018, mongo_database="mydb")
        self.assertEqual(s.resolve_mongo_uri(), "mongodb://mongodb:27018/mydb")       # 没有用户名就不带认证参数
        s = self.make(mongo_username="admin", mongo_password="p@ss:w/ord?#")
        self.assertEqual(s.resolve_mongo_uri(), "mongodb://admin:p%40ss%3Aw%2Ford%3F%23@127.0.0.1:27017/tradingagentscn?authSource=admin")
        s = self.make(mongo_username="u", mongo_auth_source="other", mongo_database="db2")
        self.assertEqual(s.resolve_mongo_uri(), "mongodb://u:@127.0.0.1:27017/db2?authSource=other")

    def test_env_file(self):
        path = self.env_file(f"MONGO_URI=mongodb://a:b@h1:27017/db\nMONGODB_URL={MONGO_URI}\n"
                             "MONGODB_CONNECTION_STRING=mongodb://c:d@h3:27017/db\n")
        self.assertEqual(self.make(mongo_env_file=str(path)).resolve_mongo_uri(), MONGO_URI)        # MONGODB_URL 优先
        path = self.env_file("MONGO_URI=mongodb://a:b@h1:27017/db\nMONGODB_CONNECTION_STRING=mongodb://c:d@h3:27017/db\n")
        self.assertEqual(self.make(mongo_env_file=str(path)).resolve_mongo_uri(), "mongodb://a:b@h1:27017/db")
        path = self.env_file("MONGODB_URL=\nMONGODB_CONNECTION_STRING=mongodb://c:d@h3:27017/db\n")   # 空值跳过
        self.assertEqual(self.make(mongo_env_file=str(path)).resolve_mongo_uri(), "mongodb://c:d@h3:27017/db")
        self.assertEqual(self.make(mongo_env_file=str(self.root / "nope.env")).resolve_mongo_uri(), "")  # 文件不存在
        self.assertEqual(self.make(mongo_env_file=str(path), mongo_host="h9").resolve_mongo_uri(), "mongodb://c:d@h3:27017/db")

    def test_direct_uri_beats_everything(self):
        path = self.env_file(f"MONGODB_URL={MONGO_URI}")
        self.assertEqual(self.make(mongo_uri="  mongodb://direct:27017/db  ", mongo_env_file=str(path), mongo_host="h9")
                         .resolve_mongo_uri(), "mongodb://direct:27017/db")

    def test_rewrite(self):
        s = self.make(mongo_uri=MONGO_URI, mongo_uri_rewrite="mongodb:27017=127.0.0.1:27017")
        self.assertEqual(s.resolve_mongo_uri(), "mongodb://admin:file-pw@127.0.0.1:27017/tradingagentscn?authSource=admin")
        # 每一项按第一个 "=" 拆成 旧=新；没有 "=" 或左边为空的项忽略
        s = self.make(mongo_uri="mongodb://a@h:1/db,second:2/db?replicaSet=rs0",
                      mongo_uri_rewrite="a@h=u:p@h,h:1=h1:1,novalue, =ignored,rs0=rs1")
        self.assertEqual(s.resolve_mongo_uri(), "mongodb://u:p@h1:1/db,second:2/db?replicaSet=rs1")
        self.assertEqual(self.make(mongo_uri_rewrite="x=y").resolve_mongo_uri(), "")      # 没有连接串时 rewrite 不凭空造出

    def test_rewrite_applies_to_env_file_uri_and_components(self):
        path = self.env_file(f"MONGODB_URL={MONGO_URI}")
        s = self.make(mongo_env_file=str(path), mongo_uri_rewrite="mongodb:27017=127.0.0.1:27017")
        self.assertEqual(s.resolve_mongo_uri(), "mongodb://admin:file-pw@127.0.0.1:27017/tradingagentscn?authSource=admin")
        s = self.make(mongo_host="mongodb", mongo_uri_rewrite="mongodb:27017=127.0.0.1:27017")
        self.assertEqual(s.resolve_mongo_uri(), "mongodb://127.0.0.1:27017/tradingagentscn")


class TestTushareToken(SettingsCase):
    def test_direct_token_wins(self):
        path = self.env_file("TUSHARE_TOKEN=tok-from-file")
        self.assertEqual(self.make(tushare_token="  tok-direct  ", tushare_env_file=str(path)).resolve_tushare_token(), "tok-direct")

    def test_from_env_file(self):
        path = self.env_file("TUSHARE_TOKEN=tok-from-file\nOTHER=abc\n")
        self.assertEqual(self.make(tushare_env_file=str(path)).resolve_tushare_token(), "tok-from-file")
        self.assertEqual(self.make(tushare_env_file=str(path), tushare_token_key="OTHER").resolve_tushare_token(), "abc")
        self.assertEqual(self.make(tushare_env_file=str(path), tushare_token_key="MISSING").resolve_tushare_token(), "")
        self.assertEqual(self.make(tushare_env_file=str(self.root / "nope.env")).resolve_tushare_token(), "")
        self.assertEqual(self.make().resolve_tushare_token(), "")


class TestSecretsAreNeverShown(SettingsCase):
    def test_every_secret_field_is_covered(self):
        names = set(Settings.model_fields)
        self.assertTrue(set(SECRET_FIELDS) <= names)
        for field in names:                                   # 名字里带这些词的都必须按密钥处理
            if any(word in field for word in ("password", "secret", "token", "uri")) and field not in NON_SECRET:
                self.assertIn(field, SECRET_FIELDS, field)

    def test_safe_summary_hides_values(self):
        s = self.make(mongo_uri=MONGO_URI, tushare_token="tok-secret-123")
        summary = s.safe_summary()
        text = json.dumps(summary, ensure_ascii=False)
        for secret in ("file-pw", MONGO_URI, "tok-secret-123", "pw-not-a-secret"):
            self.assertNotIn(secret, text)
        self.assertEqual(summary["mongo_uri"], {"set": True})
        self.assertEqual(summary["tushare_token"], {"set": True})
        self.assertEqual(summary["admin_password"], {"set": True})
        self.assertEqual(summary["jwt_secret"], {"set": True})                 # 随机生成的也算已配置
        self.assertEqual(summary["mongo_password"], {"set": False})
        self.assertIsInstance(summary["data_dir"], str)                          # 非密钥项照常展示

    def test_set_flags(self):
        summary = self.make().safe_summary()
        self.assertEqual([summary[k] for k in ("admin_password", "mongo_uri", "tushare_token", "jwt_secret")],
                         [{"set": True}, {"set": False}, {"set": False}, {"set": True}])
        summary = self.make(admin_password="", mongo_host="mongodb", mongo_password="x", jwt_secret="").safe_summary()
        self.assertEqual([summary[k] for k in ("admin_password", "mongo_uri", "mongo_password", "jwt_secret")],
                         [{"set": False}, {"set": True}, {"set": True}, {"set": True}])
        summary = self.make(tushare_token="tok-secret-123").safe_summary()
        self.assertEqual(summary["tushare_token"], {"set": True})
        self.assertEqual(len(summary), len(Settings.model_fields))


class TestSelfCheck(SettingsCase):
    def test_warnings(self):
        self.assertEqual(len(self.make().warnings()), 2)                       # 没有 Mongo、没有 token
        msgs = self.make(admin_password="").warnings()
        self.assertEqual(len(msgs), 3)
        self.assertTrue(any("后台登录已禁用" in m for m in msgs))
        for weak in ("admin", "password", "changeme", "123456"):
            self.assertTrue(any("弱口令" in m for m in self.make(admin_password=weak).warnings()), weak)
        self.assertEqual(self.make(mongo_uri=MONGO_URI, tushare_token="tok").warnings(), [])

    def test_required_problems(self):
        msgs = self.make(admin_password="<change-me>", mongo_uri="<mongo-uri>", tushare_token="<token>").required_problems()
        self.assertEqual([m.split(" ")[0] for m in msgs], ["POOL5D_ADMIN_PASSWORD", "POOL5D_MONGO_URI", "POOL5D_TUSHARE_TOKEN"])
        self.assertTrue(all("占位符" in m for m in msgs))
        # 不跑流水线（只评分）时，Mongo 与 token 不是必需的
        self.assertEqual(self.make(pipeline_enabled=False).required_problems(), [])
        # 不跑流水线时，.env.example 里的占位符留着也不拦启动
        self.assertEqual(self.make(pipeline_enabled=False, mongo_uri="<mongo-uri>", tushare_token="<token>").required_problems(), [])
        self.assertEqual(len(self.make(pipeline_enabled=False, admin_password="<x>").required_problems()), 1)
        self.assertEqual(self.make(mongo_uri=MONGO_URI, tushare_token="tok").required_problems(), [])
        self.assertEqual(len(self.make().required_problems()), 2)              # 没配：缺 Mongo 与 token（密码为空不算问题）


class TestPathsAndDefaults(SettingsCase):
    def test_location_constants(self):
        self.assertEqual(SERVICE_DIR, PROJECT_ROOT / "pool5d_service")
        self.assertEqual(PROJECT_ROOT.name, "pool5d")
        self.assertEqual(REPO_ROOT, PROJECT_ROOT.parent)
        self.assertTrue((PROJECT_ROOT / "pool5d" / "predict.py").is_file())
        self.assertTrue((PROJECT_ROOT / "configs" / "pool_definition.yaml").is_file())
        self.assertEqual(DEFAULT_MODELS_DIR, PROJECT_ROOT / "outputs" / "production")

    def test_defaults(self):
        s = Settings(_env_file=None)
        self.assertEqual((s.port, s.host, s.env, s.models_dir, s.data_dir, s.instance_dir, s.log_dir),
                         (8010, "0.0.0.0", "prod", DEFAULT_MODELS_DIR, SERVICE_DIR / "data", SERVICE_DIR / "instance",
                          SERVICE_DIR / "logs"))
        self.assertEqual((s.pipeline_enabled, s.pipeline_workers, s.pipeline_history_days, s.snapshot_recompute_days,
                          s.snapshot_keep_days), (True, 4, 365, 3, 120))
        self.assertEqual((s.mongo_database, s.mongo_auth_source, s.tushare_token_key, s.tushare_pace), ("tradingagentscn", "admin", "TUSHARE_TOKEN", 0.3))
        self.assertEqual((s.admin_password, s.mongo_uri, s.tushare_token, s.pool_config), ("", "", "", ""))

    def test_derived_paths_and_dirs(self):
        s = self.make(data_dir=self.root / "d", instance_dir=self.root / "i", log_dir=self.root / "l")
        self.assertEqual([s.raw_dir, s.datasets_dir, s.snapshots_dir, s.state_dir, s.pool_dir],
                         [self.root / "d" / n for n in ("raw", "datasets", "snapshots", "state", "pool")])
        self.assertEqual(s.db_path, self.root / "i" / "pool5d.db")
        self.assertIsNone(s.pool_config_path)
        self.assertEqual(self.make(pool_config="configs/x.yaml").pool_config_path, Path("configs/x.yaml"))
        self.assertEqual(self.make().cors_origin_list, [])
        self.assertEqual(self.make(cors_origins=" http://a , ,http://b ").cors_origin_list, ["http://a", "http://b"])
        for d in (s.data_dir, s.instance_dir, s.log_dir, s.state_dir):
            self.assertFalse(d.exists())
        s.ensure_dirs()
        for d in (s.data_dir, s.instance_dir, s.log_dir, s.state_dir):
            self.assertTrue(d.is_dir())
        s.ensure_dirs()                                                      # 重复调用无害

    def test_jwt_secret_is_random_when_empty(self):
        a, b = self.make().jwt_secret, self.make().jwt_secret
        self.assertNotEqual(a, b)
        self.assertEqual(len(a), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in a))
        self.assertEqual(self.make(jwt_secret="fixed-secret").jwt_secret, "fixed-secret")


class TestEnvLoading(SettingsCase):
    def test_env_prefix(self):
        with mock.patch.dict(os.environ, {"POOL5D_PORT": "9001", "POOL5D_PIPELINE_WORKERS": "2", "POOL5D_CORS_ORIGINS": "http://a,http://b",
                                          "POOL5D_PIPELINE_ENABLED": "false", "UNRELATED_PORT": "1"}):
            s = Settings(_env_file=None)
        self.assertEqual((s.port, s.pipeline_workers, s.cors_origin_list, s.pipeline_enabled), (9001, 2, ["http://a", "http://b"], False))

    def test_explicit_arguments_beat_environment(self):
        with mock.patch.dict(os.environ, {"POOL5D_PORT": "9001"}):
            self.assertEqual(Settings(_env_file=None, port=9002).port, 9002)

    def test_dotenv_file(self):
        path = self.env_file("POOL5D_ADMIN_PASSWORD=from-file\nPOOL5D_PORT=9002\nPOOL5D_MONGO_HOST=filehost\n"
                             "# POOL5D_PORT=1\nPOOL5D_PIPELINE_WORKERS=3\n", name="svc.env")
        s = Settings(_env_file=str(path))
        self.assertEqual((s.admin_password, s.port, s.mongo_host, s.pipeline_workers), ("from-file", 9002, "filehost", 3))
        with mock.patch.dict(os.environ, {"POOL5D_PORT": "9003"}):            # 环境变量优先于文件
            self.assertEqual(Settings(_env_file=str(path)).port, 9003)
        self.assertEqual(Settings(_env_file=str(self.root / "nope.env")).port, 8010)

    def test_range_validation(self):
        for kwargs in ({"port": 0}, {"port": 65536}, {"pipeline_history_days": 100}, {"pipeline_history_days": 3651},
                       {"mongo_timeout_ms": 10}, {"tushare_pace": -1}, {"max_request_body_mb": 0}, {"snapshot_keep_days": 10},
                       {"jwt_expire_hours": 24 * 31}, {"pipeline_workers": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                Settings(**{**BASE, **kwargs})
        s = self.make(port=65535, pipeline_history_days=200, snapshot_keep_days=20)
        self.assertEqual((s.port, s.pipeline_history_days, s.snapshot_keep_days), (65535, 200, 20))

    def test_unknown_environment_keys_are_ignored(self):
        with mock.patch.dict(os.environ, {"POOL5D_NOT_A_SETTING": "x"}):
            self.assertEqual(Settings(_env_file=None).port, 8010)

    def test_get_settings_is_cached_until_reset(self):
        marker = object()
        with mock.patch.object(settings_mod, "Settings", return_value=marker) as factory, mock.patch.object(settings_mod, "_settings", None):
            self.assertIs(get_settings(), marker)
            self.assertIs(get_settings(), marker)
            self.assertEqual(factory.call_count, 1)
            reset_settings()
            self.assertIs(get_settings(), marker)
            self.assertEqual(factory.call_count, 2)


if __name__ == "__main__":
    unittest.main()
