"""策略：股票池内的"持有 N 日"轮动。模型策略、等权基准、随机基准共用这一套下单逻辑。

交易日 T 的决策只使用 T-1 收盘后可知的信息（T-1 的分数与 T-1 的股票池）：
  1. 卖出：持有满 N 个交易日且当日可卖（未停牌、开盘未跌停）的仓位；卖不出顺延到下一日。
     持仓计数与 qlib 一致 —— 买入当日收盘记为第 1 日，所以 T 日买入的仓位在 T+N 日卖出，
     与标签 Ref($open,-6)/Ref($open,-1)-1 的"T+1 开盘买、T+6 开盘卖"严格对应。
  2. 买入：T-1 入池、当前未持有、当日可买（未停牌、开盘未涨停）的股票按分数从高到低填满空位；
     涨停买不进的顺延给下一名；当日卖出的不回买。
两种资金分配（sizing）：
  topk   模型策略：单只目标金额 = min(账户价值 × invest_ratio / topk, 可用现金 × invest_ratio / 空位数)。
  equal  等权基准：当日预算 = min(账户价值 × invest_ratio / N, 可用现金 × invest_ratio)，等分给全部新入池股票。
         不设持仓上限，每个交易日新开一批、持有 N 日，任意时刻最多叠加 N 批。

下单方式参照 qlib.contrib.strategy.TopkDropoutStrategy：先在持仓副本上试算（卖出后才知道有多少现金），
再把同样的订单交给执行器在真实账户上成交。
"""

from __future__ import annotations

import copy
from typing import Iterable, Optional

import pandas as pd
from qlib.backtest.decision import Order, TradeDecisionWO
from qlib.contrib.strategy.signal_strategy import BaseSignalStrategy

PoolMap = dict[pd.Timestamp, tuple[str, ...]]
SIZINGS = ("topk", "equal")


class HoldNDaysStrategy(BaseSignalStrategy):
    def __init__(
        self,
        *,
        signal,
        hold_days: int = 5,
        topk: int = 10,
        sizing: str = "topk",
        invest_ratio: float = 0.95,
        pool: Optional[PoolMap] = None,
        min_score: Optional[float] = None,
        buyable: Optional[dict] = None,
        **kwargs,
    ):
        if sizing not in SIZINGS:
            raise ValueError(f"sizing 必须是 {SIZINGS} 之一，收到 {sizing!r}")
        super().__init__(signal=signal, risk_degree=invest_ratio, **kwargs)
        self.hold_days = int(hold_days)
        self.topk = int(topk)
        self.sizing = sizing
        self.invest_ratio = float(invest_ratio)
        self.pool = pool  # {日期: 股票代码元组}；None 表示不限制，只按分数买
        self.min_score = None if min_score is None else float(min_score)  # 分数门槛：低于门槛的候选不买，空位留现金
        self.buyable = buyable  # {交易日: 当日允许买入的股票}；None 表示不限制（次日开盘过滤用）
        # 成交流水与每日决策摘要，供事后核对（持仓明细另由执行器记录）
        self.trades: list[dict] = []
        self.decisions: list[dict] = []

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred = self.signal.get_signal(start_time=pred_start_time, end_time=pred_end_time)
        if isinstance(pred, pd.DataFrame):
            pred = pred.iloc[:, 0]

        exchange = self.trade_exchange
        cur = copy.deepcopy(self.trade_position)  # 试算用的持仓副本
        bar = self.trade_calendar.get_freq()
        held_today = set(cur.get_stock_list())  # 当日卖出的也不回买

        # ---- 卖出：持有满 N 日且可卖
        sell_orders = []
        for code in list(cur.get_stock_list()):
            if cur.get_stock_count(code, bar) < self.hold_days:
                continue
            if not exchange.is_stock_tradable(code, trade_start_time, trade_end_time, direction=Order.SELL):
                continue
            order = Order(code, cur.get_stock_amount(code), Order.SELL, trade_start_time, trade_end_time)
            if not exchange.check_order(order):
                continue
            sell_orders.append(order)
            exchange.deal_order(order, position=cur)

        # ---- 买入候选：T-1 入池、未持有、可买，按分数从高到低
        n_slots = self.topk - len(cur.get_stock_list())
        candidates: list[str] = []
        n_scored = 0
        allowed = None
        if self.buyable is not None:
            allowed = self.buyable.get(pd.Timestamp(trade_start_time).normalize(), frozenset())
        if pred is not None and (self.sizing == "equal" or n_slots > 0):
            names = None if self.pool is None else self.pool.get(pd.Timestamp(pred_start_time))
            scores = pred.reindex(names) if names is not None else pred
            scores = scores.dropna()
            if self.min_score is not None and self.sizing == "topk":
                scores = scores[scores > self.min_score]
            scores = scores.sort_values(ascending=False)
            n_scored = len(scores)
            for code in scores.index:
                if code in held_today:
                    continue
                if self.sizing == "topk" and len(candidates) >= n_slots:
                    break
                if allowed is not None and code not in allowed:
                    continue
                if not exchange.is_stock_tradable(code, trade_start_time, trade_end_time, direction=Order.BUY):
                    continue
                candidates.append(code)

        # ---- 买入
        buy_orders = []
        if candidates:
            value = cur.calculate_value()
            cash = cur.get_cash()
            r = self.invest_ratio
            if self.sizing == "topk":
                each = min(value * r / self.topk, cash * r / n_slots)
            else:
                each = min(value * r / self.hold_days, cash * r) / len(candidates)
            for code in candidates:
                price = exchange.get_deal_price(code, trade_start_time, trade_end_time, direction=Order.BUY)
                factor = exchange.get_factor(code, trade_start_time, trade_end_time)
                amount = exchange.round_amount_by_trade_unit(each / price, factor)
                if not amount > 0:
                    continue
                order = Order(code, amount, Order.BUY, trade_start_time, trade_end_time)
                buy_orders.append(order)
                exchange.deal_order(order, position=cur)  # 仅用于扣减副本上的现金，真成交由执行器完成

        self.decisions.append({
            "date": pd.Timestamp(trade_start_time).normalize(),
            "held": len(held_today),
            "sell": len(sell_orders),
            "slots": n_slots,
            "scored": n_scored,
            "cand": len(candidates),
            "buy": len(buy_orders),
        })
        return TradeDecisionWO(sell_orders + buy_orders, self)

    def post_exe_step(self, execute_result: Optional[list]) -> None:
        for order, trade_val, trade_cost, trade_price in execute_result or []:
            if trade_val <= 0:
                continue
            self.trades.append({
                "date": pd.Timestamp(order.start_time).normalize(),
                "inst": order.stock_id,
                "side": "buy" if order.direction == Order.BUY else "sell",
                "amount": order.amount,
                "deal_amount": order.deal_amount,
                "price": trade_price,
                "value": trade_val,
                "cost": trade_cost,
            })
