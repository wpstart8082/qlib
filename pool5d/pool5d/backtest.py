"""回测口径：交易所与执行、净值与指标、等权股票池的解析计算、池内随机基准。

所有回测共用一套设置（configs/base.yaml 的 backtest 段 → BacktestSpec）：
  - 信号在 T-1 收盘后产生，按 T 日开盘价成交（deal_price=open）。
  - 涨跌停按未复权价判断（$open/$factor 与 Tushare 涨跌停价比较）；停牌不可交易。
  - 费用：买入 open_cost、卖出 close_cost、最低佣金 min_cost、100 股整手。
  - 指标一律用复利口径（年化 252 日）；qlib 自带 risk_analysis 默认是算术累加口径（238 日），不可直接比较。
"""

from __future__ import annotations

import copy
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from math import sqrt
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .strategy import HoldNDaysStrategy, PoolMap

ANN = 252
LIMIT_BUY = "($up_limit > 0) & (($open / $factor) >= $up_limit * 0.999)"
LIMIT_SELL = "($down_limit > 0) & (($open / $factor) <= $down_limit * 1.001)"


@dataclass(frozen=True)
class BacktestSpec:
    start: str
    end: str
    account: float = 1_000_000.0
    topk: int = 10
    min_score: Optional[float] = None   # 分数不高于它的不买（只对概率/收益类分数有意义）；None 表示不设门槛
    hold_days: int = 5
    invest_ratio: float = 0.95
    deal_price: str = "open"
    open_cost: float = 0.00075
    close_cost: float = 0.00125
    min_cost: float = 5.0
    trade_unit: Optional[int] = 100
    benchmark: Optional[str] = "SH000300"
    limit_buy: str = LIMIT_BUY
    limit_sell: str = LIMIT_SELL

    @classmethod
    def from_config(cls, cfg: Optional[dict] = None, **overrides) -> "BacktestSpec":
        from .config import load_config

        cfg = cfg or load_config()
        b = cfg["backtest"]
        base = dict(
            start=cfg["splits"]["valid1_start"],
            end=cfg["splits"]["test_end"],
            account=float(b["account"]),
            topk=int(b["topk"]),
            hold_days=int(cfg["project"]["hold_days"]),
            invest_ratio=float(b["invest_ratio"]),
            deal_price=b["deal_price_field"],
            open_cost=float(b["open_cost"]),
            close_cost=float(b["close_cost"]),
            min_cost=float(b["min_cost"]),
            trade_unit=b.get("trade_unit", 100),
            benchmark=b.get("benchmark"),
            limit_buy=b["limit_threshold"]["buy"],
            limit_sell=b["limit_threshold"]["sell"],
        )
        base.update(overrides)
        return cls(**base)

    def scaled_costs(self, mult: float) -> "BacktestSpec":
        """成本压力测试：买卖费率同乘一个系数（最低佣金不变）。"""
        return replace(self, open_cost=self.open_cost * mult, close_cost=self.close_cost * mult)


# ---------------------------------------------------------------- 股票池与分数


def pool_map(pool: pd.DataFrame) -> PoolMap:
    """{日期: 股票代码元组}。"""
    if pool is None or len(pool) == 0:
        return {}
    return {pd.Timestamp(day): tuple(g["inst"]) for day, g in pool.groupby("trade_date", sort=True)}


def make_scores(dates, insts, values, name: str = "score") -> pd.Series:
    """模型分数 / 基准分数统一成 (datetime, instrument) 多重索引的 Series。"""
    idx = pd.MultiIndex.from_arrays(
        [pd.to_datetime(np.asarray(dates)), np.asarray(insts)], names=["datetime", "instrument"]
    )
    return pd.Series(np.asarray(values, dtype=float), index=idx, name=name)


def empty_scores() -> pd.Series:
    return make_scores([], [], [])


def _window(pool: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """取 [start, end] 内的池明细；起点向前多留 10 个自然日，保证回测首日有 T-1 的池。"""
    if pool is None or len(pool) == 0:
        return pd.DataFrame(columns=["trade_date", "inst"])
    lo = (pd.Timestamp(start) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    d = pool[(pool["trade_date"] >= lo) & (pool["trade_date"] <= pd.Timestamp(end).strftime("%Y-%m-%d"))]
    return d


def random_scores(pool: pd.DataFrame, start: str, end: str, seed: int) -> pd.Series:
    """池内随机打分：每个 (交易日, 股票) 一个 U(0,1)，与模型分数走完全相同的下单逻辑。"""
    d = _window(pool, start, end)
    rng = np.random.default_rng(seed)
    return make_scores(d["trade_date"], d["inst"], rng.random(len(d)), name="random")


def equal_scores(pool: pd.DataFrame, start: str, end: str) -> pd.Series:
    d = _window(pool, start, end)
    return make_scores(d["trade_date"], d["inst"], np.ones(len(d)), name="equal")


def pool_codes(pool: pd.DataFrame, start: str, end: str) -> list[str]:
    return sorted(_window(pool, start, end)["inst"].unique().tolist())


# ---------------------------------------------------------------- 交易所与执行


def build_exchange(spec: BacktestSpec, codes="all"):
    """按回测口径建交易所。codes 传股票池涉及过的标的列表可以大幅提速。"""
    from qlib.backtest import Exchange

    return Exchange(
        freq="day",
        start_time=spec.start,
        end_time=spec.end,
        codes=codes,
        deal_price=spec.deal_price,
        limit_threshold=(spec.limit_buy, spec.limit_sell),
        open_cost=spec.open_cost,
        close_cost=spec.close_cost,
        min_cost=spec.min_cost,
        trade_unit=spec.trade_unit,
    )


def scale_costs(exchange, mult: float):
    """复用已加载的行情，只改费率（交易所对象在成交过程中无状态，浅拷贝后改属性即可）。"""
    ex = copy.copy(exchange)
    ex.open_cost = exchange.open_cost * mult
    ex.close_cost = exchange.close_cost * mult
    return ex


@dataclass
class BacktestResult:
    report: pd.DataFrame       # 日频：account, return(费前), cost, turnover, value, cash, bench, net(费后)
    trades: pd.DataFrame       # 成交流水
    decisions: pd.DataFrame    # 每日决策摘要
    spec: BacktestSpec
    tag: str = ""

    @property
    def stats(self) -> dict:
        return perf_stats(self.report)


_CAL_TAIL: dict = {}


def calendar_tail() -> tuple[pd.Timestamp, pd.Timestamp]:
    """(倒数第二个交易日, 最后一个交易日)。"""
    from qlib.config import C
    from qlib.data import D

    key = str(C.provider_uri)
    if key not in _CAL_TAIL:
        last = pd.Timestamp(D.calendar(freq="day")[-1])
        _CAL_TAIL[key] = (pd.Timestamp(D.calendar(end_time=last, freq="day")[-2]), last)
    return _CAL_TAIL[key]


def clamp_end(end: str) -> str:
    """回测截止日最多到日历倒数第二天。

    qlib 取交易步长时要读截止日的下一个日历点（utils.py get_step_time），停在日历最后一天会越界；
    少一个交易日对结果的影响可以忽略，文档里注明即可。
    """
    end_ts = pd.Timestamp(end)
    prev, last = calendar_tail()
    if end_ts >= last:
        return str(prev.date())
    return str(end_ts.date())


def run_backtest(exchange, strategy: HoldNDaysStrategy, spec: BacktestSpec, tag: str = "") -> BacktestResult:
    """在一个已建好的交易所上跑一次回测（交易所可跨多次回测复用，账户与执行器每次新建）。"""
    from qlib.backtest.account import Account
    from qlib.backtest.backtest import collect_data_loop
    from qlib.backtest.executor import SimulatorExecutor
    from qlib.backtest.utils import CommonInfrastructure

    start, end = str(pd.Timestamp(spec.start).date()), clamp_end(spec.end)
    bench_cfg = {} if spec.benchmark is None else {"benchmark": spec.benchmark, "start_time": start, "end_time": end}
    account = Account(init_cash=spec.account, pos_type="Position", benchmark_config=bench_cfg)
    common = CommonInfrastructure(trade_account=account, trade_exchange=exchange)
    strategy.reset_common_infra(common)
    executor = SimulatorExecutor(
        time_per_step="day", start_time=start, end_time=end, generate_portfolio_metrics=True, common_infra=common
    )
    ret: dict = {}
    for _ in collect_data_loop(start, end, strategy, executor, return_value=ret):
        pass
    report = ret["portfolio_dict"]["1day"][0].copy()
    report["net"] = report["return"] - report["cost"]
    return BacktestResult(
        report=report,
        trades=pd.DataFrame(strategy.trades),
        decisions=pd.DataFrame(strategy.decisions).set_index("date") if strategy.decisions else pd.DataFrame(),
        spec=spec,
        tag=tag,
    )


def run_scores(scores: pd.Series, pools: PoolMap, spec: BacktestSpec, exchange=None, sizing: str = "topk",
               tag: str = "", buyable: Optional[dict] = None) -> BacktestResult:
    """由分数跑一次回测；未给交易所时按全市场行情新建一个。buyable = {交易日: 当日允许买入的股票}，None 表示不限制。"""
    if exchange is None:
        exchange = build_exchange(spec)
    strategy = HoldNDaysStrategy(
        signal=scores, hold_days=spec.hold_days, topk=spec.topk, sizing=sizing,
        invest_ratio=spec.invest_ratio, pool=pools, min_score=spec.min_score, buyable=buyable,
    )
    return run_backtest(exchange, strategy, spec, tag=tag)


# ---------------------------------------------------------------- 指标


def _cum(r: pd.Series) -> pd.Series:
    return (1.0 + r.astype(float)).cumprod()


def _compound(r: pd.Series) -> float:
    return float((1.0 + r.astype(float)).prod())


def perf_stats(report: pd.DataFrame, ret_col: str = "net", bench_col: Optional[str] = "bench") -> dict:
    """复利口径的绩效指标。annual_return / max_drawdown 与 qlib risk_analysis(mode="product", N=252) 一致。"""
    r = report[ret_col].astype(float)
    n = len(r)
    out: dict = {"start": str(report.index[0].date()), "end": str(report.index[-1].date()), "trading_days": n}
    if n == 0:
        return out
    cum = _cum(r)
    nav = float(cum.iloc[-1])
    years = n / ANN
    std = float(r.std(ddof=1)) if n > 1 else float("nan")
    ann_ret = nav ** (1.0 / years) - 1.0
    mdd = float((cum / cum.cummax() - 1.0).min())
    out.update({
        "total_return": nav - 1.0,
        "annual_return": ann_ret,
        "annual_vol": std * sqrt(ANN),
        "sharpe": float(r.mean()) / std * sqrt(ANN) if std > 0 else float("nan"),
        "max_drawdown": mdd,
        "calmar": ann_ret / abs(mdd) if mdd < 0 else float("nan"),
    })
    if "turnover" in report:
        out["turnover_annual"] = float(report["turnover"].sum()) / years
    if "cost" in report:
        out["cost_annual"] = float(report["cost"].sum()) / years
    if "value" in report and "account" in report:
        out["avg_stock_ratio"] = float((report["value"] / report["account"]).mean())
    if bench_col and bench_col in report and report[bench_col].notna().all():
        b = report[bench_col].astype(float)
        bcum = _cum(b)
        b_ann = float(bcum.iloc[-1]) ** (1.0 / years) - 1.0
        out["bench_annual_return"] = b_ann
        out["bench_max_drawdown"] = float((bcum / bcum.cummax() - 1.0).min())
        out["excess_annual"] = ann_ret - b_ann
    return out


def _period_return(g: pd.DataFrame, col: str) -> float:
    return _compound(g[col]) - 1.0 if col in g else float("nan")


def yearly_stats(report: pd.DataFrame, ret_col: str = "net", bench_col: str = "bench") -> pd.DataFrame:
    """分年：收益、年内最大回撤、基准收益、超额、换手。"""
    rows = []
    for year, g in report.groupby(report.index.year):
        cum = _cum(g[ret_col])
        b_ret = _period_return(g, bench_col) if bench_col in g else float("nan")
        ret = float(cum.iloc[-1]) - 1.0
        rows.append({
            "year": int(year),
            "trading_days": len(g),
            "return": ret,
            "max_drawdown": float((cum / cum.cummax() - 1.0).min()),
            "bench_return": b_ret,
            "excess_return": ret - b_ret,
            "turnover": float(g["turnover"].sum()) if "turnover" in g else float("nan"),
        })
    return pd.DataFrame(rows)


def halfyear_stats(report: pd.DataFrame, ret_col: str = "net", bench_col: str = "bench") -> pd.DataFrame:
    """分半年度收益（用于"多数半年度子区间跑赢基准"的检验）。"""
    key = report.index.year.astype(str) + np.where(report.index.month <= 6, "H1", "H2")
    rows = [{"period": p, "return": _period_return(g, ret_col), "bench_return": _period_return(g, bench_col) if bench_col in g else float("nan")}
            for p, g in report.groupby(key)]
    return pd.DataFrame(rows)


def round_trips(trades: pd.DataFrame, calendar: Sequence) -> pd.DataFrame:
    """把成交流水配对成"一买一卖"的回合，逐笔核算收益（仍持有的未平仓回合不计）。"""
    pos = {pd.Timestamp(d): i for i, d in enumerate(calendar)}
    lots: dict[str, deque] = defaultdict(deque)
    rows = []
    if trades.empty:
        return pd.DataFrame(columns=["inst", "buy_date", "sell_date", "hold_days", "ret_gross", "ret_net", "value", "cost"])
    order = trades.assign(_o=trades["side"].map({"sell": 0, "buy": 1})).sort_values(["date", "_o"], kind="stable")
    for t in order.itertuples():
        q = lots[t.inst]
        if t.side == "buy":
            q.append({"date": t.date, "amount": t.deal_amount, "value": t.value, "cost": t.cost, "price": t.price})
            continue
        remain = t.deal_amount
        while remain > 1e-9 and q:
            lot = q[0]
            take = min(remain, lot["amount"])
            frac = take / lot["amount"]
            rows.append({
                "inst": t.inst,
                "buy_date": lot["date"],
                "sell_date": t.date,
                "hold_days": pos.get(pd.Timestamp(t.date), np.nan) - pos.get(pd.Timestamp(lot["date"]), np.nan),
                "ret_gross": t.price / lot["price"] - 1.0,
                "ret_net": (t.value * frac - t.cost * frac) / (lot["value"] * frac + lot["cost"] * frac) - 1.0,
                "value": lot["value"] * frac,
                "cost": (lot["cost"] + t.cost) * frac,
            })
            lot["amount"] -= take
            lot["value"] *= 1 - frac
            lot["cost"] *= 1 - frac
            remain -= take
            if lot["amount"] <= 1e-9:
                q.popleft()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 等权股票池基准（解析计算）


def load_prices(codes, start: str, end: str) -> pd.DataFrame:
    """回测用行情：open / close（前复权）与引擎同口径的"开盘不可买 / 不可卖"标记。"""
    from qlib.data import D

    df = D.features(codes, ["$open", "$close", LIMIT_BUY, LIMIT_SELL], start_time=start, end_time=end, freq="day")
    df.columns = ["open", "close", "limit_buy", "limit_sell"]
    suspended = df["close"].isna()
    # 与 Exchange._update_limit 一致：比较式遇 NaN 为 False，停牌日另外置为不可交易
    df["limit_buy"] = df["limit_buy"].fillna(False).astype("bool") | suspended
    df["limit_sell"] = df["limit_sell"].fillna(False).astype("bool") | suspended
    return df


def equal_weight_analytic(prices: pd.DataFrame, pools: PoolMap, spec: BacktestSpec, calendar: Sequence = ()) -> pd.DataFrame:
    """等权股票池基准的解析计算（可买零碎股、只有比例费用、无最低佣金）。

    与 HoldNDaysStrategy(sizing="equal") 在 trade_unit=None、min_cost=0 时的引擎回测逐日一致：
    每个交易日卖出持有满 N 日的仓位，再用 min(账户价值×invest_ratio/N, 现金×invest_ratio) 等权买入当日新入池股票。
    prices 需覆盖 [start, end]；calendar 传完整交易日序列时，回测首日也能取到 T-1 的股票池（与引擎一致）。
    返回与引擎回测同格式的日频报表（无 bench 列）。
    """
    days = prices.index.get_level_values("datetime").unique().sort_values()
    open_w = prices["open"].unstack("instrument").reindex(days)
    close_w = prices["close"].unstack("instrument").reindex(days)
    buy_w = prices["limit_buy"].unstack("instrument").reindex(days)
    sell_w = prices["limit_sell"].unstack("instrument").reindex(days)
    cal = [pd.Timestamp(d) for d in calendar]
    prev = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    prev_default = cal[cal.index(days[0]) - 1] if cal and cal[0] < days[0] else None

    held: dict[str, dict] = {}
    cash = float(spec.account)
    r = float(spec.invest_ratio)
    rows = []
    for i, day in enumerate(days):
        o, c, no_buy, no_sell = open_w.iloc[i], close_w.iloc[i], buy_w.iloc[i], sell_w.iloc[i]
        held_today = set(held)  # 当日卖出的也不回买
        # 卖出：持有满 N 日且可卖
        for code in list(held):
            h = held[code]
            if i - h["i"] < spec.hold_days or bool(no_sell.get(code, True)):
                continue
            price = o[code] if np.isfinite(o[code]) and o[code] > 1e-8 else h["price"]
            cash += h["shares"] * price * (1.0 - spec.close_cost)
            del held[code]
        value = cash + sum(h["shares"] * h["price"] for h in held.values())
        # 买入：T-1 入池、未持有、可买
        sig_day = prev.get(day, prev_default)  # T-1：决策用的是前一交易日的股票池
        names = pools.get(sig_day, ()) if sig_day is not None else ()
        cands = [x for x in names if x not in held_today and not bool(no_buy.get(x, True))]
        if cands:
            each = min(value * r / spec.hold_days, cash * r) / len(cands)
            for x in cands:
                price = o[x] if np.isfinite(o[x]) and o[x] > 1e-8 else c[x]
                held[x] = {"shares": each / price, "i": i, "price": price}
                cash -= each * (1.0 + spec.open_cost)
        # 收盘估值
        stock_value = 0.0
        for code, h in held.items():
            px = c[code]
            if np.isfinite(px):
                h["price"] = px
            stock_value += h["shares"] * h["price"]
        rows.append({"account": cash + stock_value, "cash": cash, "value": stock_value, "n_held": len(held)})
    out = pd.DataFrame(rows, index=pd.DatetimeIndex(days, name="datetime"))
    out["net"] = out["account"] / out["account"].shift(1) - 1.0
    out.iloc[0, out.columns.get_loc("net")] = out["account"].iloc[0] / float(spec.account) - 1.0
    return out
