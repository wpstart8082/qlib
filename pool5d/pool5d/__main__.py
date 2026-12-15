"""命令行入口：``python -m pool5d <子命令>``。

子命令与实现模块一一对应，按需惰性导入，避免 probe 之类轻量操作也拖起 qlib。
"""

from __future__ import annotations

import argparse
import faulthandler
import sys
from typing import Optional, Sequence

from . import __version__

# 各子命令共用的参数；放在子命令后面（run ... --config x）或最前面（--config x run ...）都可以。
# 子命令里的默认值用 SUPPRESS，这样没写的时候不会覆盖前面已经解析到的值。
_CONFIG_PARENT = argparse.ArgumentParser(add_help=False)
_CONFIG_PARENT.add_argument("--config", default=argparse.SUPPRESS, help="覆盖默认的 configs/base.yaml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pool5d", description="股票池内 5 日收益预测模型：数据、训练、回测、每日推理")
    parser.add_argument("--version", action="version", version=f"pool5d {__version__}")
    parser.add_argument("--config", default=None, help="覆盖默认的 configs/base.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("data-ext", parents=[_CONFIG_PARENT], help="扩展数据：权限探测 / 补采 / 建 bin / 同步 / 覆盖率报告")
    d.add_argument("action", choices=["probe", "fetch", "build", "sync", "report"])
    d.add_argument("--date", default=None, help="probe 用的交易日 YYYYMMDD（默认日历最后一天）")
    d.add_argument("--base-dir", default=None, help="sync 时用新的基础数据集目录做镜像源")
    d.add_argument("--skip-st", action="store_true", help="fetch 时跳过 ST 历史补采")
    d.add_argument("--start", default=None, help="fetch 起始日 YYYY-MM-DD（默认取配置 ext_start）")

    p = sub.add_parser("pool", parents=[_CONFIG_PARENT], help="按 configs/pool_definition.yaml 建池并输出体检报告")
    p.add_argument("--params", default=None, help="覆盖默认的 configs/pool_definition.yaml")
    p.add_argument("--no-write", action="store_true", help="只统计、不写 pool/u2/u3 字段")

    f = sub.add_parser("features", parents=[_CONFIG_PARENT], help="特征仓库：按年计算 Alpha158/F158X 与标签并落盘")
    f.add_argument("action", choices=["build"])
    f.add_argument("--feature-set", default="f158x", choices=["f158", "f158x"])
    f.add_argument("--start", default=None, help="起始日 YYYY-MM-DD（默认训练起点前一年）")
    f.add_argument("--end", default=None, help="截止日 YYYY-MM-DD（默认 splits.test_end）")
    f.add_argument("--kernels", type=int, default=None, help="并行进程数（默认取配置 qlib.kernels）")

    b = sub.add_parser("baseline", parents=[_CONFIG_PARENT], help="计算并落盘基准：等权股票池 + 池内随机选股")
    b.add_argument("--periods", default="V1,V2", help="评估区间，逗号分隔（V1 / V2 / TEST）")
    b.add_argument("--seeds", type=int, default=100, help="随机种子数")
    b.add_argument("--jobs", type=int, default=8, help="随机回测的并行进程数")
    b.add_argument("--force", action="store_true", help="已存在也重新计算")
    b.add_argument("--topk", type=int, default=None,
                   help="随机选股基准的持仓数（默认取回测配置的 topk）；与默认值不同时结果另存为 *_k<持仓数>")
    b.add_argument("--include-test", action="store_true", help="允许计算留出测试期的基准（最终评估时才用）")

    v = sub.add_parser("validate", parents=[_CONFIG_PARENT], help="数据与特征校验（镜像 / 扩展字段 / ST / 标签 / 特征 / 缩放 / 股票池）")
    v.add_argument("--checks", default=None, help="要跑的校验项，逗号分隔（默认全部）")
    v.add_argument("--seed", type=int, default=20261211, help="抽样随机种子")

    r = sub.add_parser("run", parents=[_CONFIG_PARENT], help="按实验配置 yaml 跑实验并写入台账")
    r.add_argument("experiments", nargs="+", help="实验配置 configs/experiments/*.yaml，可给多个")
    r.add_argument("--periods", default="V1,V2", help="评估区间，逗号分隔（V1 / V2 / TEST）")
    r.add_argument("--include-test", action="store_true", help="允许评估留出测试期 TEST（最终配置只评估一次）")
    r.add_argument("--workers", type=int, default=1, help="并行的实验数（线程）")
    r.add_argument("--n-jobs", type=int, default=None, help="每个实验的训练线程数（默认 总线程数/并行实验数）")
    r.add_argument("--only", default=None, help="只跑名字包含该子串的实验")

    s = sub.add_parser("search", parents=[_CONFIG_PARENT], help="R3 超参搜索（Optuna，只用 V1）")
    s.add_argument("--family", required=True, choices=["lgbm", "xgb", "catboost", "linear"], help="模型族")
    s.add_argument("--trials", type=int, default=40, help="试验次数")
    s.add_argument("--objective", default="rank_ic", choices=["rank_ic", "icir"], help="搜索目标（V1 的样本外指标）")
    s.add_argument("--parallel", type=int, default=1, help="同时进行的试验数（线程）")
    s.add_argument("--n-jobs", type=int, default=None, help="每个试验的训练线程数（默认 剩余线程数/并行数）")
    s.add_argument("--universe", default="u1", help="训练域 u1 / u2 / u3")
    s.add_argument("--feature-set", default="f158x", choices=["f158", "f158x"])
    s.add_argument("--target", default="rank", help="训练目标：rank / raw / sign / upN（如 up3）")
    s.add_argument("--day-step", type=int, default=1, help="搜索时训练集的日抽稀步长（>1 提速，只影响搜索阶段）")
    s.add_argument("--seed", type=int, default=20261211, help="TPE 采样的随机种子")
    s.add_argument("--export-top", type=int, default=None, help="不跑搜索：把已有结果的前 N 名写成复核实验配置")
    s.add_argument("--out", default=None, help="--export-top 的输出 yaml")
    s.add_argument("--seeds", default="0,1,2", help="复核实验的种子，逗号分隔")

    t = sub.add_parser("retrain", parents=[_CONFIG_PARENT], help="生产模型重训：最终配置 + 全部可用历史，每个种子一个模型")
    t.add_argument("--spec", default=None, help="生产配置 yaml（默认 configs/production.yaml）")
    t.add_argument("--as-of", default=None, help="信号日 YYYY-MM-DD（默认特征仓库的最后一个交易日）")
    t.add_argument("--n-jobs", type=int, default=None, help="训练线程数（默认 总线程数-2）")

    q = sub.add_parser("predict", parents=[_CONFIG_PARENT], help="每日推理：对股票池打分，输出 outputs/scores/score_YYYYMMDD.csv")
    q.add_argument("--date", default=None, help="打分日 YYYY-MM-DD（默认交易日历最后一天）")
    q.add_argument("--pool-file", default=None, help="外部股票池清单（csv / xlsx）；不给则由本工具按同一口径计算")
    q.add_argument("--bundle", default=None, help="模型包目录（默认 outputs/production/CURRENT 指向的版本）")
    q.add_argument("--out-dir", default=None, help="输出目录（默认 outputs/scores）")
    q.add_argument("--topk", type=int, default=None, help="建议持仓数（默认取模型包里的 topk）")
    q.add_argument("--n-jobs", type=int, default=None, help="线程数（默认 4）")

    o = sub.add_parser("report", parents=[_CONFIG_PARENT], help="交付报告：台账导出 markdown；最终模型的回测网格 / 约束判定 / 净值图")
    o.add_argument("action", choices=["ledger", "model"])
    o.add_argument("--names", default=None, help="model：实验名，逗号分隔（用已落盘的分数）")
    o.add_argument("--periods", default="V1,V2", help="model：评估区间，逗号分隔（V1 / V2 / TEST）")
    o.add_argument("--seeds", default=None, help="model：用这些种子的分数做集成，逗号分隔；不给则用已落盘的集成或单种子")
    o.add_argument("--topk", type=int, default=10, help="model：主回测的持仓数")
    o.add_argument("--topk-grid", default="5,10,20,30", help="model：回测网格的持仓数，逗号分隔")
    o.add_argument("--include-test", action="store_true", help="model：允许生成留出测试期的报告（最终评估时才用）")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    faulthandler.enable()   # 原生库崩溃（段错误）时把各线程的 Python 调用栈打到 stderr
    args = build_parser().parse_args(argv)
    if args.command == "data-ext":
        from .data_ext import main as run
    elif args.command == "pool":
        from .pool import main as run
    elif args.command == "features":
        from .features import main as run
    elif args.command == "validate":
        from .validate import main as run
    elif args.command in ("baseline", "run"):
        from .cli_eval import main as run
    elif args.command == "search":
        from .search import main as run
    elif args.command == "retrain":
        from .retrain import main as run
    elif args.command == "predict":
        from .predict import main as run
    elif args.command == "report":
        from .report import main as run
    else:  # pragma: no cover - argparse 已保证不会走到这里
        raise SystemExit(f"unknown command: {args.command}")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
