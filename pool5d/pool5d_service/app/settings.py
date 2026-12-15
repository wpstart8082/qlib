"""服务配置：全部来自环境变量 / .env，前缀 POOL5D_。

密钥类配置（管理员密码、JWT 密钥、Mongo 连接串与密码、Tushare token）只从环境变量或 .env 读取，
任何日志、接口、后台页面都不输出其值；``safe_summary`` 给后台"系统配置"页展示的是脱敏后的结果。
"""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVICE_DIR = Path(__file__).resolve().parent.parent        # pool5d/pool5d_service
PROJECT_ROOT = SERVICE_DIR.parent                            # pool5d/
REPO_ROOT = PROJECT_ROOT.parent                              # 仓库根
DEFAULT_MODELS_DIR = PROJECT_ROOT / "outputs" / "production"

# 含密钥的字段：对外只报"是否已配置"
SECRET_FIELDS = ("admin_password", "jwt_secret", "mongo_password", "mongo_uri", "tushare_token")
# 连接串里可能带密码的字段，同样不回显
REDACTED_FIELDS = ("mongo_password", "mongo_uri")


def parse_env_file(path: Path) -> dict[str, str]:
    """读 dotenv 风格的文件（KEY=VALUE，忽略注释与空行，值两侧的引号去掉）。不展开变量。"""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        out[k] = v
    return out


class Settings(BaseSettings):
    """环境变量配置。标了 * 的项改了要重启进程才生效，其余都能在后台热改。"""

    model_config = SettingsConfigDict(
        env_prefix="POOL5D_",
        env_file=(".env", str(SERVICE_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------------------------------------------------------------- 进程 *
    env: str = "prod"
    host: str = "0.0.0.0"
    port: int = Field(8010, ge=1, le=65535)
    log_level: str = "INFO"
    cors_origins: str = ""                    # 逗号分隔；空 = 不开 CORS
    max_request_body_mb: int = Field(4, ge=1, le=100)

    # ---------------------------------------------------------------- 后台与鉴权 *
    admin_username: str = "admin"
    admin_password: str = ""                  # 空 = 后台登录禁用
    jwt_secret: str = ""                      # 空 = 每次启动随机生成（重启后已登录会话失效）
    jwt_expire_hours: int = Field(12, ge=1, le=24 * 30)

    # ---------------------------------------------------------------- 目录 *
    data_dir: Path = SERVICE_DIR / "data"
    models_dir: Path = DEFAULT_MODELS_DIR     # 只读挂载：outputs/production
    instance_dir: Path = SERVICE_DIR / "instance"
    log_dir: Path = SERVICE_DIR / "logs"
    pool_config: str = ""                     # 股票池口径 yaml；空 = pool5d/configs/pool_definition.yaml

    # ---------------------------------------------------------------- Mongo（只读）*
    mongo_uri: str = ""                       # 完整连接串，优先级最高
    mongo_env_file: str = ""                  # 从别的 .env 里取连接串（如 TradingAgents-CN 的）
    mongo_host: str = "127.0.0.1"
    mongo_port: int = Field(27017, ge=1, le=65535)
    mongo_username: str = ""
    mongo_password: str = ""
    mongo_database: str = "tradingagentscn"
    mongo_auth_source: str = "admin"
    mongo_uri_rewrite: str = ""               # 宿主机直跑时把容器服务名换掉："mongodb:27017=127.0.0.1:27017"
    mongo_timeout_ms: int = Field(10000, ge=1000, le=120000)

    # ---------------------------------------------------------------- Tushare *
    tushare_token: str = ""
    tushare_env_file: str = ""                # 从别的 .env 里取 token（按 tushare_token_key）
    tushare_token_key: str = "TUSHARE_TOKEN"
    tushare_pace: float = Field(0.3, ge=0.0, le=10.0)

    # ---------------------------------------------------------------- 流水线 *
    pipeline_enabled: bool = True
    pipeline_workers: int = Field(4, ge=1, le=64)              # qlib 表达式计算的进程数；不稳定就设 1
    pipeline_history_days: int = Field(365, ge=200, le=3650)   # 滚动窗口的自然日长度；数据卷首次创建时定下
    snapshot_recompute_days: int = Field(3, ge=1, le=30)       # 每日重算最近几个交易日的快照
    snapshot_keep_days: int = Field(120, ge=20, le=1000)       # 快照文件保留的交易日数

    def model_post_init(self, __context: Any) -> None:
        if not self.jwt_secret:
            self.jwt_secret = secrets.token_hex(32)

    # ---------------------------------------------------------------- 派生路径
    @property
    def db_path(self) -> Path:
        return self.instance_dir / "pool5d.db"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "state"

    @property
    def pool_dir(self) -> Path:
        return self.data_dir / "pool"

    @property
    def pool_config_path(self) -> Optional[Path]:
        return Path(self.pool_config) if self.pool_config else None

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.instance_dir, self.log_dir, self.state_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 密钥来源
    def resolve_mongo_uri(self) -> str:
        """Mongo 连接串：POOL5D_MONGO_URI > POOL5D_MONGO_ENV_FILE 里的 MONGODB_URL / MONGO_URI /
        MONGODB_CONNECTION_STRING > 分量拼装；最后按 POOL5D_MONGO_URI_REWRITE（"旧=新"，逗号分隔）替换。"""
        uri = self.mongo_uri.strip()
        if not uri and self.mongo_env_file:
            env = parse_env_file(Path(self.mongo_env_file))
            uri = next((env[k] for k in ("MONGODB_URL", "MONGO_URI", "MONGODB_CONNECTION_STRING") if env.get(k)), "")
        if not uri:
            explicit = bool(self.mongo_username or self.mongo_password or self.mongo_host != "127.0.0.1"
                            or self.mongo_port != 27017)
            if explicit:
                auth = ""
                if self.mongo_username:
                    auth = f"{quote_plus(self.mongo_username)}:{quote_plus(self.mongo_password)}@"
                uri = f"mongodb://{auth}{self.mongo_host}:{self.mongo_port}/{self.mongo_database}"
                if self.mongo_username:
                    uri += f"?authSource={self.mongo_auth_source}"
        for pair in self.mongo_uri_rewrite.split(","):
            if "=" in pair:
                a, b = pair.split("=", 1)
                if a.strip():
                    uri = uri.replace(a.strip(), b.strip())
        return uri

    def resolve_tushare_token(self) -> str:
        """Tushare token：POOL5D_TUSHARE_TOKEN，否则到 POOL5D_TUSHARE_ENV_FILE 里按 POOL5D_TUSHARE_TOKEN_KEY 取。"""
        if self.tushare_token.strip():
            return self.tushare_token.strip()
        if self.tushare_env_file:
            return parse_env_file(Path(self.tushare_env_file)).get(self.tushare_token_key, "") or ""
        return ""

    # ---------------------------------------------------------------- 自检
    def warnings(self) -> list[str]:
        out = []
        if not self.admin_password:
            out.append("未设置 POOL5D_ADMIN_PASSWORD：后台登录已禁用（/v1/* 接口不受影响）")
        elif self.admin_password in ("admin", "password", "changeme", "123456"):
            out.append("POOL5D_ADMIN_PASSWORD 是常见弱口令，请修改")
        if not self.resolve_mongo_uri():
            out.append("未配置 Mongo 连接（POOL5D_MONGO_URI）：流水线无法取交易日历与指数行情")
        if not self.resolve_tushare_token():
            out.append("未配置 Tushare token（POOL5D_TUSHARE_TOKEN）：流水线无法拉行情")
        return out

    def required_problems(self) -> list[str]:
        """启动前的硬性检查（warnings 是提醒，这里列的是不解决就没法干活的）。返回空列表 = 没问题。"""
        out = []
        # 占位符只查真正用得上的项：不跑流水线时 Mongo 与 token 留着 .env.example 的占位符也不该拦住启动
        items = [("POOL5D_ADMIN_PASSWORD", self.admin_password)]
        if self.pipeline_enabled:
            items += [("POOL5D_MONGO_URI", self.resolve_mongo_uri()), ("POOL5D_TUSHARE_TOKEN", self.resolve_tushare_token())]
        for name, value in items:
            if "<" in value and ">" in value:
                out.append(f"{name} 还是 .env.example 里的占位符，没有替换成真实值")
        if self.pipeline_enabled:
            if not self.resolve_mongo_uri():
                out.append("未配置 Mongo 连接（POOL5D_MONGO_URI）：流水线取不到交易日历和指数行情")
            if not self.resolve_tushare_token():
                out.append("未配置 Tushare token（POOL5D_TUSHARE_TOKEN）：流水线拉不到行情")
        return out

    def safe_summary(self) -> dict[str, Any]:
        """给后台展示的配置：密钥只报是否已配置。"""
        data = self.model_dump(mode="json")
        for k in SECRET_FIELDS:
            data[k] = {"set": bool(self.resolve_mongo_uri()) if k == "mongo_uri" else bool(data.get(k))}
        return data


class StartupConfigError(RuntimeError):
    """配置不完整，服务启动不了。message 里列出缺的是哪几项。"""


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None
