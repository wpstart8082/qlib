"""命令行入口。

    python -m pool5d_service                      启动 API 服务（单进程，同容器里的启动方式）
    python -m pool5d_service create-key --name tradingagents-cn
                                                   签发一个 API 密钥，明文只在这一次打印

数据流水线是另一个入口：``python -m pool5d_service.pipeline sync``。
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from typing import Any


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .app.main import create_app
    from .app.settings import StartupConfigError, get_settings

    s = get_settings()
    try:
        app = create_app(s)          # 在这里就建好应用：配置不完整时下面给出清楚的提示，而不是 uvicorn 的一段调用栈
    except StartupConfigError as e:
        print(f"启动失败：{e}", file=sys.stderr)
        return 2
    uvicorn.run(app, host=args.host or s.host, port=args.port or s.port, workers=1, log_config=None, access_log=False)
    return 0


def _create_key(args: argparse.Namespace) -> int:
    from .app.auth import generate_api_key
    from .app.db import init_db, make_engine, make_session_factory
    from .app.db_models import ApiKey
    from .app.settings import Settings

    s = Settings()
    s.instance_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(s.db_path)
    init_db(engine)
    raw, key_hash, prefix = generate_api_key()
    expires = datetime.now(timezone.utc) + timedelta(days=args.days) if args.days else None
    session = make_session_factory(engine)()
    try:
        row = ApiKey(key_hash=key_hash, key_prefix=prefix, name=args.name, note=args.note, enabled=True,
                     rate_limit_per_min=args.rate, daily_quota=args.quota, expires_at=expires)
        session.add(row)
        session.commit()
    finally:
        session.close()
    print(f"已签发密钥「{args.name}」（编号 {row.id}，前缀 {prefix}…）")
    print(f"明文只显示这一次，请立即保存：\n\n{raw}\n")
    print("调用方式：请求头 X-API-Key: <明文>")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pool5d_service", description="pool5d 评分服务")
    sub = parser.add_subparsers(dest="command")
    serve = sub.add_parser("serve", help="启动 API 服务")
    serve.add_argument("--host", help="默认 POOL5D_HOST")
    serve.add_argument("--port", type=int, help="默认 POOL5D_PORT")
    key = sub.add_parser("create-key", help="签发一个 API 密钥")
    key.add_argument("--name", required=True, help="密钥名称，如 tradingagents-cn")
    key.add_argument("--note", default="")
    key.add_argument("--rate", type=int, default=60, help="每分钟调用上限，0 = 不限")
    key.add_argument("--quota", type=int, default=0, help="每日调用配额，0 = 不限")
    key.add_argument("--days", type=int, default=0, help="有效天数，0 = 永久")
    args = parser.parse_args(argv)
    return _create_key(args) if args.command == "create-key" else _serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
