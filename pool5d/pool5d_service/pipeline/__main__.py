"""命令行入口：``python -m pool5d_service.pipeline {sync,status}``

容器里由 API 进程以子进程方式调用 sync；在宿主机上也可以直接跑，用来单独验证流水线
（配置同样读 POOL5D_ 前缀的环境变量和 .env，数据目录用 --data-dir 指定）。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from .runner import BJT, EXIT_ERROR, Options, read_status, run_sync


def build_options(args: argparse.Namespace) -> Options:
    from pool5d_service.app.settings import Settings

    s = Settings()
    return Options(
        data_dir=Path(args.data_dir or s.data_dir),
        history_days=args.history_days or s.pipeline_history_days,
        workers=args.workers or s.pipeline_workers,
        recompute_days=s.snapshot_recompute_days,
        keep_days=s.snapshot_keep_days,
        pool_config=str(s.pool_config_path) if s.pool_config_path else None,
        mongo_uri=s.resolve_mongo_uri(),
        mongo_db=s.mongo_database,
        mongo_timeout_ms=s.mongo_timeout_ms,
        tushare_token=s.resolve_tushare_token(),
        tushare_pace=s.tushare_pace,
        reconcile=not args.no_reconcile,
        force=bool(args.force),
    )


def _log(msg: str) -> None:
    print(f"[{datetime.now(BJT):%H:%M:%S}] {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pool5d_service.pipeline", description="pool5d 评分服务的数据流水线")
    sub = parser.add_subparsers(dest="command", required=True)
    sync = sub.add_parser("sync", help="拉行情、重建数据集、建池、生成快照")
    sync.add_argument("--data-dir", help="数据目录（默认 POOL5D_DATA_DIR）")
    sync.add_argument("--workers", type=int, help="qlib 表达式计算的进程数（默认 POOL5D_PIPELINE_WORKERS）")
    sync.add_argument("--history-days", type=int, help="滚动窗口的自然日长度，只在数据目录首次创建时生效")
    sync.add_argument("--force", action="store_true", help="即使当日已就绪也完整重建")
    sync.add_argument("--no-reconcile", action="store_true", help="跳过与 Mongo 的收盘价对账")
    sync.add_argument("--trigger", default="manual", help="记录到运行历史里的触发来源")
    sync.add_argument("--json", action="store_true", help="结束时把结果以 JSON 打到标准输出")
    st = sub.add_parser("status", help="查看数据目录的当前状态")
    st.add_argument("--data-dir")
    args = parser.parse_args(argv)

    # 第三方库的告警走 stderr；进度信息走 stdout
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", stream=sys.stderr)

    if args.command == "status":
        from pool5d_service.app.settings import Settings

        data = read_status(Path(args.data_dir) if args.data_dir else Settings().data_dir)
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        return 0

    opts = build_options(args)
    if not opts.tushare_token:
        _log("没有 Tushare token：请设置 POOL5D_TUSHARE_TOKEN 或 POOL5D_TUSHARE_ENV_FILE")
        return EXIT_ERROR
    code, result = run_sync(opts, log=_log, trigger=args.trigger)
    if args.json:
        print(json.dumps({"exit_code": code, **result}, ensure_ascii=False, default=str))
    return code


if __name__ == "__main__":
    sys.exit(main())
