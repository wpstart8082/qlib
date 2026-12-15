"""交付报告：实验台账导出、最终模型的回测网格与净值图。

全部基于已落盘的分数（outputs/preds）与基准（outputs/baselines），不重新训练：
  ledger  实验台账 experiments.csv -> experiments.md（按轮次分表）
  model   指定实验在指定区间的：IC、持仓数 × 成本系数的回测网格、淘汰约束逐条判定、分年与分半年收益
          （对照等权股票池与沪深300）、逐笔回合统计、净值图，写到 outputs/report/<实验名>/

用法：
  python -m pool5d report ledger
  python -m pool5d report model --names r3c_lgbm_t012 --periods V1,V2
留出测试期只在最终评估时跑一次，需要显式 --include-test。
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .backtest import halfyear_stats, pool_map, round_trips, run_scores, scale_costs, yearly_stats
from .config import Paths, load_config, load_paths

Log = Callable[[str], None]
LEDGER_COLS = ("name", "universe", "feature_set", "target", "period", "seed", "model", "topk", "cost_mult", "rank_ic",
               "icir", "pos_month_rate", "annual_return", "max_drawdown", "excess_annual", "beat_ew_halfyears",
               "fit_seconds")
GRID_COLS = ("topk", "cost_mult", "annual_return", "total_return", "max_drawdown", "sharpe", "turnover_annual",
             "cost_annual", "avg_stock_ratio", "excess_annual", "beat_ew_halfyears")


# ---------------------------------------------------------------- markdown 表


def _finite(v) -> bool:
    try:
        return v is not None and np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _cell(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}" if np.isfinite(v) else ""
    if v is None or v is pd.NA:
        return ""
    return str(v).replace("|", "\\|").replace("\n", " ")


def pct(v, digits: int = 2) -> str:
    """带符号的百分比；空值留白。"""
    return f"{float(v):+.{digits}%}" if _finite(v) else ""


def ratio(v, digits: int = 0) -> str:
    """不带符号的比例；空值留白。"""
    return f"{float(v):.{digits}%}" if _finite(v) else ""


def num(v, digits: int = 2) -> str:
    """普通数字（夏普、t 值等）；空值留白。"""
    return f"{float(v):.{digits}f}" if _finite(v) else ""


def md_table(df: pd.DataFrame) -> str:
    """DataFrame -> markdown 表（不依赖 tabulate）。浮点保留 4 位，空值留白。"""
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(_cell(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([head, sep, *body])


def export_ledger_md(paths: Optional[Paths] = None) -> Path:
    """实验台账 CSV -> markdown（按轮次分表），与 CSV 放在同一目录。"""
    paths = paths or load_paths()
    src = paths.ledger_dir / "experiments.csv"
    if not src.exists():
        raise FileNotFoundError(f"还没有实验台账 {src}")
    df = pd.read_csv(src)
    out = df[[c for c in LEDGER_COLS if c in df.columns]].copy()
    for c in ("annual_return", "max_drawdown", "excess_annual"):
        out[c] = out[c].map(pct)
    for c in ("pos_month_rate", "beat_ew_halfyears"):
        out[c] = out[c].map(ratio)
    out["fit_seconds"] = out["fit_seconds"].map(lambda v: f"{float(v):.0f}" if _finite(v) else "")
    out = out.rename(columns={"name": "实验", "universe": "训练域", "feature_set": "特征", "target": "标签", "period": "区间",
                              "seed": "种子", "model": "模型", "topk": "持仓数", "cost_mult": "成本倍数", "rank_ic": "RankIC",
                              "icir": "ICIR", "pos_month_rate": "IC为正月份", "annual_return": "年化", "max_drawdown": "最大回撤",
                              "excess_annual": "相对沪深300", "beat_ew_halfyears": "跑赢等权池半年", "fit_seconds": "耗时(s)"})
    parts = [f"# 实验台账", "",
             f"导出自 `{src.name}`，共 {len(df)} 行（每个 实验 × 区间 × 种子 一行）。IC 只在股票池样本上计算；"
             "年化收益与最大回撤为复利口径；种子 -1 表示种子集成。", ""]
    for rnd, g in out.groupby(df["round"].fillna("").values, sort=True):
        parts += [f"## {rnd or '未分轮次'}（{len(g)} 行）", "", md_table(g.reset_index(drop=True)), ""]
    dst = paths.ledger_dir / "experiments.md"
    dst.write_text("\n".join(parts), encoding="utf-8")
    return dst


# ---------------------------------------------------------------- 已落盘的分数


def pred_file(paths: Paths, name: str, period: str, tag: str) -> Path:
    return paths.outputs_dir / "preds" / f"{name}__{period}__{tag}.parquet"


def available_tags(paths: Paths, name: str, period: str) -> list[str]:
    """某个实验在某区间已落盘的分数标签：seed0 / seed1 / … / ens。"""
    prefix = f"{name}__{period}__"
    return sorted(p.stem[len(prefix):] for p in (paths.outputs_dir / "preds").glob(f"{prefix}*.parquet"))


def select_scores(paths: Paths, name: str, period: str, seeds: Optional[Sequence[int]] = None) -> tuple[pd.Series, list[str]]:
    """取报告用的分数。

    给了 seeds：用这些种子的分数做秩分位平均（与实验里的种子集成同一口径）；
    没给：有集成文件（ens）就用集成，否则用第一个种子。返回 (分数, 用到的标签)。
    """
    from .runner import rank_average

    tags = available_tags(paths, name, period)
    if not tags:
        raise FileNotFoundError(f"{name} 在 {period} 没有已落盘的分数，请先运行该实验")
    if seeds is not None:
        use = [f"seed{int(s)}" for s in seeds]
    else:
        use = ["ens"] if "ens" in tags else tags[:1]
    missing = [t for t in use if t not in tags]
    if missing:
        raise FileNotFoundError(f"{name} 在 {period} 缺少分数文件：{missing}（已有 {tags}）")
    return rank_average([pd.read_parquet(pred_file(paths, name, period, t))["score"] for t in use]), use


# ---------------------------------------------------------------- 一个实验在一个区间的报告


def constraint_checks(ic: dict, annual: float, annual_2x: float, max_drawdown: float, beat_ew: float,
                      base: Optional[dict], topk: Optional[int] = None) -> pd.DataFrame:
    """淘汰约束逐条判定（计划第二节：全部满足才算有效候选）。基准未落盘时，依赖基准的各条留空。

    topk：本报告的持仓数。随机组合的收益分布与持仓数有关，落盘的随机基准持仓数不同时，依赖它的两条
    （年化超出随机均值 1 个标准差、回撤不超过随机中位数的 1.2 倍）留空并提示另算一份；
    等权股票池与持仓数无关，照常判定。
    """
    def row(name: str, ok, detail: str) -> dict:
        return {"约束": name, "满足": {True: "是", False: "否", None: ""}[ok], "数值": detail}

    rows = [row("Rank IC 为正，且过半月份为正",
                (bool(ic["rank_ic"] > 0 and ic["pos_month_rate"] > 0.5) if _finite(ic.get("rank_ic")) else None),
                f"IC {ic.get('rank_ic', np.nan):.4f}，IC 为正的月份占 {ratio(ic.get('pos_month_rate'))}")]
    names = ("年化收益超出随机组合均值 1 个标准差", "多数半年度子区间跑赢等权股票池", "成本翻倍后仍跑赢等权股票池",
             "最大回撤不超过随机组合中位数的 1.2 倍")
    if base is None:
        return pd.DataFrame([*rows, *(row(n, None, "该区间没有落盘基准") for n in names)])
    same_k = topk is None or int(base.get("topk", topk)) == int(topk)
    hint = ("" if same_k else f"落盘的随机基准是持仓 {base.get('topk')} 只的，不能直接比；先运行 baseline --topk {topk}")
    thr = base["annual_return_mean"] + base["annual_return_std"]
    dd_thr = 1.2 * abs(base["max_drawdown_median"])
    return pd.DataFrame([
        *rows,
        row(names[0], bool(annual > thr) if same_k else None, f"{pct(annual)} vs 门槛 {pct(thr)}" if same_k else hint),
        row(names[1], (bool(beat_ew > 0.5) if _finite(beat_ew) else None), f"跑赢的半年度占 {ratio(beat_ew)}"),
        row(names[2], bool(annual_2x > base["ew_annual_return"]),
            f"{pct(annual_2x)} vs 等权池 {pct(base['ew_annual_return'])}"),
        row(names[3], bool(abs(max_drawdown) <= dd_thr) if same_k else None,
            f"{pct(max_drawdown)} vs 门槛 {pct(-dd_thr)}" if same_k else hint),
    ])


def baseline_table(base: Optional[dict], stats: dict, topk: Optional[int] = None) -> pd.DataFrame:
    """对照基准：模型、等权股票池、池内随机选股分布、沪深300。"""
    rows = [{"组合": "模型（本报告）", "年化": pct(stats.get("annual_return")), "最大回撤": pct(stats.get("max_drawdown")),
             "夏普": num(stats.get("sharpe")), "说明": ""}]
    if base is not None:
        other_k = topk is not None and int(base.get("topk", topk)) != int(topk)
        rows += [
            {"组合": "等权股票池", "年化": pct(base["ew_annual_return"]), "最大回撤": pct(base["ew_max_drawdown"]),
             "夏普": num(base.get("ew_sharpe")), "说明": "每日 1/5 资金等权买入全部入池股票，持有 5 日"},
            {"组合": "池内随机选股", "年化": f"{pct(base['annual_return_mean'])} ± {base['annual_return_std']:.2%}",
             "最大回撤": f"中位数 {pct(base['max_drawdown_median'])}", "夏普": num(base.get("sharpe_mean")),
             "说明": f"{base['n_seeds']} 个随机种子，同样只持 topk={base['topk']} 只"
                     + ("（与本报告的持仓数不同，仅供参考）" if other_k else "")},
            {"组合": "沪深300", "年化": pct(base.get("bench_annual_return")), "最大回撤": pct(base.get("bench_max_drawdown")),
             "夏普": "", "说明": "市场参照"},
        ]
    return pd.DataFrame(rows)


def payoff_table(score: pd.Series, labels: pd.Series, ks: Sequence[int] = (1, 3, 5, 10, 20), lags: int = 5) -> pd.DataFrame:
    """按分数名次分组的 5 日标签均值（费前）：池内全部、前 k 名、按池内分数分位的十分位（10 = 分数最高）。

    每日先在组内等权、再对交易日平均（与 IC 同口径），不是资金加权的组合收益；
    当日入池不足 k 只时"前 k 名"就是当日全部股票。相对池内 = 组均值 − 当日池内均值 的平均；
    t 值对该差值序列做 Newey-West（标签有 lags 阶重叠）；为正半年度 = 差值的半年均值大于 0 的半年度占比。
    """
    from .dataset import newey_west_t

    df = pd.DataFrame({"label": labels.astype(float), "score": score.astype(float)}).dropna()
    day = df.index.get_level_values("datetime")
    g = df.groupby(day, sort=True)
    df["rk"] = g["score"].rank(ascending=False, method="first")
    df["dec"] = np.ceil(g["score"].rank(pct=True, method="first") * 10).clip(1, 10).astype(int)
    pool = df["label"].groupby(day).mean()
    half_of = {d: f"{d.year}H{1 if d.month <= 6 else 2}" for d in day.unique()}

    def one(name: str, mask: np.ndarray, n_avg: float) -> dict:
        sel = df.loc[mask]
        grp = sel["label"].groupby(day[mask]).mean()
        edge = (grp - pool).dropna()
        by_half = edge.groupby(edge.index.map(half_of)).mean()
        return {"分组": name, "每日平均只数": float(n_avg), "平均5日收益": float(grp.mean()), "相对池内均值": float(edge.mean()),
                "t值": float(newey_west_t(edge.to_numpy(), lags)), "为正的半年度占比": float((by_half > 0).mean())}

    rows = [{"分组": "池内全部", "每日平均只数": float(df.groupby(day).size().mean()), "平均5日收益": float(pool.mean()),
             "相对池内均值": 0.0, "t值": np.nan, "为正的半年度占比": np.nan}]
    rows += [one(f"前 {k} 名", (df["rk"] <= k).to_numpy(), float(df["rk"].le(k).groupby(day).sum().mean())) for k in ks]
    rows += [one(f"第 {d} 十分位", (df["dec"] == d).to_numpy(), float(df["dec"].eq(d).groupby(day).sum().mean()))
             for d in range(10, 0, -1)]
    return pd.DataFrame(rows)


def trip_summary(trips: pd.DataFrame) -> dict:
    """逐笔回合（一买一卖）的统计：笔数、胜率、费前/费后平均收益。"""
    if trips.empty:
        return {"n_trips": 0, "win_rate": np.nan, "mean_gross": np.nan, "mean_net": np.nan, "mean_hold": np.nan}
    net, gross = trips["ret_net"].astype(float), trips["ret_gross"].astype(float)
    return {"n_trips": int(len(trips)), "win_rate": float((net > 0).mean()), "mean_gross": float(gross.mean()),
            "mean_net": float(net.mean()), "mean_hold": float(trips["hold_days"].mean())}


def _cjk_fonts() -> list[str]:
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    return [n for n in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC",
                        "Arial Unicode MS", "DejaVu Sans") if n in names]


def equity_figure(report: pd.DataFrame, ew: Optional[pd.DataFrame], path: Path, title: str) -> None:
    """净值（复利）与回撤图：模型、等权股票池、沪深300。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.sans-serif": _cjk_fonts(), "axes.unicode_minus": False}):
        fig, (ax_nav, ax_dd) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
        model = (1.0 + report["net"].astype(float)).cumprod()
        ax_nav.plot(report.index, model, color="#c0392b", linewidth=1.5, label="模型")
        if "bench" in report and report["bench"].notna().all():
            ax_nav.plot(report.index, (1.0 + report["bench"].astype(float)).cumprod(), color="#7f8c8d", linewidth=1.0,
                        label="沪深300")
        if ew is not None and len(ew):
            ax_nav.plot(ew.index, (1.0 + ew["net"].astype(float)).cumprod(), color="#2980b9", linewidth=1.0, label="等权股票池")
        ax_nav.axhline(1.0, color="black", linewidth=0.6)
        ax_nav.set_ylabel("净值（起点 = 1）")
        ax_nav.set_title(title, fontsize=11)
        ax_nav.grid(alpha=0.3)
        ax_nav.legend(loc="best", fontsize=9)
        dd = model / model.cummax() - 1.0
        ax_dd.fill_between(dd.index, dd.to_numpy(), 0.0, color="#c0392b", alpha=0.35, step="post")
        ax_dd.set_ylabel("模型回撤")
        ax_dd.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)


def model_report_one(ctx, name: str, period: str, seeds: Optional[Sequence[int]] = None, topk: int = 10,
                     topk_grid: Sequence[int] = (5, 10, 20, 30), cost_mults: Sequence[float] = (1.0, 2.0),
                     log: Log = print) -> Path:
    """一个实验在一个区间的完整报告：网格 / 约束 / 分年 / 分半年 / 回合 / 净值图。返回 markdown 文件路径。"""
    from .baselines import load_baselines
    from .dataset import daily_rank_ic, ic_summary
    from .runner import backtest_scores

    paths = ctx.paths
    score, tags = select_scores(paths, name, period, seeds)
    labels = pd.read_parquet(pred_file(paths, name, period, tags[0]))["label"]
    ic = ic_summary(daily_rank_ic(score, labels), ctx.cfg["project"]["hold_days"])
    # 持仓数对应的基准；这一档没算过时退回默认基准（等权股票池的对照仍可用，随机分布的两条约束会留空）
    base = load_baselines(paths, period, topk=topk) or load_baselines(paths, period)
    start, end = ctx.bounds(period)
    payoff = payoff_table(score, labels, lags=int(ctx.cfg["project"]["hold_days"]))

    grid_rows = []
    for k in topk_grid:
        for m in cost_mults:
            row = {"topk": int(k), "cost_mult": float(m), **backtest_scores(ctx, period, score, topk=int(k), cost_mult=float(m))}
            grid_rows.append(row)
            log(f"  {name} [{period}] 持仓 {k} 成本 ×{m:g}：年化 {row['annual_return']:.2%} 回撤 {row['max_drawdown']:.2%}")
    grid = pd.DataFrame(grid_rows)[[c for c in GRID_COLS if c in grid_rows[0]]]

    def pick(k: int, m: float) -> dict:
        return next(r for r in grid_rows if r["topk"] == k and r["cost_mult"] == m)

    main, stress = pick(topk, 1.0), pick(topk, 2.0)

    out_dir = paths.outputs_dir / "report" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out_dir / f"{period}_grid.csv", index=False, encoding="utf-8-sig")

    spec, ex = ctx.exchange(period)
    res = run_scores(score, pool_map(ctx.pool), dataclasses.replace(spec, topk=topk), exchange=ex, tag=period)
    yearly = yearly_stats(res.report).rename(columns={"return": "model_return", "max_drawdown": "model_max_drawdown",
                                                       "bench_return": "bench_return"})
    half = halfyear_stats(res.report).rename(columns={"return": "model_return", "bench_return": "bench_return"})
    if base is not None:
        ew_year = yearly_stats(base["ew_report"]).set_index("year")[["return"]].rename(columns={"return": "ew_pool_return"})
        yearly = yearly.set_index("year").join(ew_year).reset_index()
        half = half.set_index("period").join(base["ew_halfyears"].set_index("period")[["return"]].rename(
            columns={"return": "ew_pool_return"})).reset_index()
    payoff.to_csv(out_dir / f"{period}_payoff.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(out_dir / f"{period}_yearly.csv", index=False, encoding="utf-8-sig")
    half.to_csv(out_dir / f"{period}_halfyear.csv", index=False, encoding="utf-8-sig")
    trips = round_trips(res.trades, ctx.cal.days)
    ts = trip_summary(trips)
    yearly_trips = (trips.groupby(pd.to_datetime(trips["buy_date"]).dt.year).apply(
        lambda g: pd.Series(trip_summary(g)), include_groups=False).reset_index(names=["year"]) if ts["n_trips"] else pd.DataFrame())
    yearly_trips.to_csv(out_dir / f"{period}_trips.csv", index=False, encoding="utf-8-sig")
    equity_figure(res.report, None if base is None else base["ew_report"], out_dir / f"{period}_equity.png",
                  f"{name}  {start} ~ {end}  持仓 {topk} 只、持有 5 日")

    checks = constraint_checks(ic, main["annual_return"], stress["annual_return"], main["max_drawdown"],
                               main.get("beat_ew_halfyears"), base, topk=topk)
    bt = ctx.cfg["backtest"]
    trip_cost = float(bt["open_cost"]) + float(bt["close_cost"])

    def col(name: str, fn) -> pd.Series:
        """网格里的指标列套上格式化函数；没有基准时相关列不存在，留白。"""
        s = grid[name] if name in grid.columns else pd.Series(np.nan, index=grid.index, dtype=float)
        return s.map(fn)

    show = pd.DataFrame({"持仓数": grid["topk"], "成本": ["×1（基准）" if m == 1.0 else f"×{m:g}" for m in grid["cost_mult"]],
                         "年化": col("annual_return", pct), "最大回撤": col("max_drawdown", pct), "夏普": col("sharpe", num),
                         "年换手": col("turnover_annual", lambda v: f"{float(v):.0f}" if _finite(v) else ""),
                         "平均仓位": col("avg_stock_ratio", ratio), "相对沪深300": col("excess_annual", pct),
                         "跑赢等权池的半年度": col("beat_ew_halfyears", ratio)})
    yr_show = yearly.copy()
    for c in ("model_return", "model_max_drawdown", "bench_return", "ew_pool_return"):
        if c in yr_show:
            yr_show[c] = yr_show[c].map(pct)
    if "excess_return" in yr_show:
        yr_show["excess_return"] = yr_show["excess_return"].map(pct)
    if "turnover" in yr_show:
        yr_show["turnover"] = yr_show["turnover"].map(lambda v: f"{float(v):.0f}" if _finite(v) else "")
    yr_show = yr_show.rename(columns={"year": "年", "trading_days": "交易日", "model_return": "模型", "model_max_drawdown": "模型回撤",
                                      "bench_return": "沪深300", "ew_pool_return": "等权股票池", "excess_return": "相对沪深300",
                                      "turnover": "年换手"})
    front = [c for c in ("年", "交易日", "模型", "模型回撤", "等权股票池", "沪深300", "相对沪深300", "年换手") if c in yr_show]
    yr_show = yr_show[front + [c for c in yr_show.columns if c not in front]]
    hy_show = half.rename(columns={"period": "半年度", "model_return": "模型", "bench_return": "沪深300",
                                   "ew_pool_return": "等权股票池"})
    for c in ("模型", "沪深300", "等权股票池"):
        if c in hy_show:
            hy_show[c] = hy_show[c].map(pct)
    payoff_show = pd.DataFrame({"分组": payoff["分组"], "每日平均只数": payoff["每日平均只数"].map(lambda v: f"{v:.1f}"),
                                "5 日平均收益（费前）": payoff["平均5日收益"].map(pct),
                                "相对池内均值": payoff["相对池内均值"].map(pct),
                                "t 值": payoff["t值"].map(num), "为正的半年度": payoff["为正的半年度占比"].map(ratio)})
    parts = [
        f"### {name} · {period}（{start} ~ {end}）", "",
        f"分数来源：{', '.join(tags)}；标签：T+1 开盘买入、持有 5 个交易日；回测口径见 `docs/03_模型回测报告.md`。", "",
        f"- Rank IC {ic['rank_ic']:.4f}，ICIR {ic['icir']:.3f}，IC 为正的月份占 {ic['pos_month_rate']:.0%}"
        f"（Newey-West t 值 {ic['t_stat']:.1f}，{ic['n_days']} 个交易日）",
        f"- 持仓 {topk} 只、成本 ×1：年化 {pct(main['annual_return'])}，最大回撤 {pct(main['max_drawdown'])}，"
        f"夏普 {main['sharpe']:.2f}，年换手 {main['turnover_annual']:.0f}，平均仓位 {ratio(main.get('avg_stock_ratio'))}",
        (f"- 逐笔回合 {ts['n_trips']} 笔：费后胜率 {ratio(ts['win_rate'])}，单笔费前平均 {pct(ts['mean_gross'])}、"
         f"费后平均 {pct(ts['mean_net'])}，平均持有 {ts['mean_hold']:.1f} 个交易日") if ts["n_trips"] else "- 没有已平仓的回合",
        "", "#### 淘汰约束（全部满足才算有效候选）", "", md_table(checks), "",
        "#### 持仓数 × 成本", "", md_table(show), "",
        "#### 对照基准", "", md_table(baseline_table(base, main, topk=topk)), "",
        "#### 按分数名次的 5 日平均收益（费前）", "",
        "每日先在组内等权、再对交易日平均；相对池内均值 = 组均值 − 当日池内均值，t 值为 Newey-West（5 阶）。"
        f"往返成本约 {trip_cost:.2%}：组的平均收益要高于它，费后才是正的。", "",
        md_table(payoff_show), "",
        "#### 分年", "", md_table(yr_show), "",
        "#### 分半年度（复利）", "", md_table(hy_show), "",
        f"![净值]({name}/{period}_equity.png)", "",
    ]
    md = out_dir / f"{period}.md"
    md.write_text("\n".join(parts), encoding="utf-8")
    return md


def model_report(names: Sequence[str], periods: Sequence[str], seeds: Optional[Sequence[int]] = None, topk: int = 10,
                 topk_grid: Sequence[int] = (5, 10, 20, 30), cost_mults: Sequence[float] = (1.0, 2.0),
                 paths: Optional[Paths] = None, cfg: Optional[dict] = None, log: Log = print) -> list[Path]:
    """对若干实验 × 区间生成报告，并把各段拼成 outputs/report/report.md。"""
    from .runner import EvalContext

    ctx = EvalContext(paths or load_paths(), cfg or load_config(), log=log)
    written = []
    for name in names:
        for period in periods:
            written.append(model_report_one(ctx, name, period, seeds=seeds, topk=topk, topk_grid=topk_grid,
                                            cost_mults=cost_mults, log=log))
    base = ctx.paths.outputs_dir / "report"
    parts = ["# 回测报告（由 `python -m pool5d report model` 生成）", ""]
    for md in sorted(written):
        parts += [md.read_text(encoding="utf-8")]
    (base / "report.md").write_text("\n".join(parts), encoding="utf-8")
    return written


def check_periods(periods: Sequence[str], include_test: bool = False) -> None:
    """留出测试期只做最终评估，必须显式允许。"""
    if "TEST" in periods and not include_test:
        raise SystemExit("留出测试期只做最终评估：需要显式加 --include-test")


def main(args) -> int:
    paths = load_paths(load_config(getattr(args, "config", None)))
    if args.action == "ledger":
        print(f"台账已导出：{export_ledger_md(paths)}")
        return 0
    periods = [p.strip() for p in args.periods.split(",") if p.strip()]
    check_periods(periods, bool(getattr(args, "include_test", False)))
    seeds = [int(s) for s in args.seeds.split(",")] if getattr(args, "seeds", None) else None
    grid = [int(k) for k in args.topk_grid.split(",")]
    for md in model_report([n.strip() for n in args.names.split(",") if n.strip()], periods, seeds=seeds, topk=args.topk,
                           topk_grid=grid, paths=paths):
        print(f"报告：{md}")
    return 0
