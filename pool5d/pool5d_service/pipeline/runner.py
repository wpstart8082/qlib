"""流水线编排：一次 sync = 拉行情 → 重建数据集 → 扩展字段 → 建池 → 快照 → 切换 current。

设计要点：

- 每次都在新目录里整份重建，成功后才把 datasets/CURRENT 指过去（原子改名），失败就删掉新目录。
  不做增量追加，所以结果是幂等的，任何一步坏掉都能自愈。
- 当日数据没到位（行情未发布、Tushare 每日指标未更新）不是错误：以 not_ready 退出，
  由调度器隔一段时间再试。已就绪的那一天始终可用。
- 进度写到 state/last_run.json，API 进程读它来显示阶段，不经过数据库。
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from pool5d.data_ext import day_status, readiness_message, ts_to_inst
from pool5d.pool import PoolParams
from pool5d.tushare_api import TushareClient, TushareError

from . import dataset_build, ext, poolbuild, snapshot
from .layout import Layout
from .mongo_source import MongoReader, MongoUnavailable, scrub
from .snapshot import write_json_atomic
from .tushare_raw import DAILY_FIELDS, DAILY_NUMERIC, FACTOR_FIELDS, FACTOR_NUMERIC, fetch_parts, have_dates, load_parts

Log = Callable[[str], None]
PROJECT_ROOT = Path(__file__).resolve().parents[2]        # pool5d/
BJT = timezone(timedelta(hours=8))
EXIT_OK, EXIT_ERROR, EXIT_BUSY, EXIT_NOT_READY = 0, 1, 3, 4
# 复权因子比行情多往前拉一段，保证窗口第一天的因子有"前值"可填（与全历史口径一致）
FACTOR_LOOKBACK_DAYS = 45
RAW_KEEP_BEHIND_DAYS = 60         # 窗口起点之前的行情分片保留这么多天，再早的删掉
FORWARD_DAYS = 40                # 交易日历多取这么多天，用来判断"今天是不是交易日、期望日是哪天"


class NotReady(Exception):
    """当日数据还没到位，等下次重试。"""


@dataclass
class Options:
    data_dir: Path
    history_days: int = 365
    workers: int = 4
    recompute_days: int = 3
    keep_days: int = 120
    feature_set: str = "f158x"
    pool_config: Optional[str] = None
    mongo_uri: str = ""
    mongo_db: str = "tradingagentscn"
    mongo_timeout_ms: int = 10000
    tushare_token: str = ""
    tushare_pace: float = 0.3
    reconcile: bool = True
    force: bool = False            # 即使当日已就绪也完整重建


def _now() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")


def _iso(d8: str) -> str:
    return f"{d8[:4]}-{d8[4:6]}-{d8[6:]}"


def _part_date(path: Path) -> str:
    return path.stem.split("_", 1)[1]


class Progress:
    """把当前阶段写到 state/last_run.json。"""

    def __init__(self, path: Path, run_id: str, trigger: str = "cron"):
        self.path = path
        self.data: dict = {"run_id": run_id, "trigger": trigger, "status": "running", "stage": "start",
                           "message": "", "started_at": _now(), "updated_at": _now()}
        self._write()

    def update(self, stage: str, message: str = "", **extra) -> None:
        self.data.update(stage=stage, message=message, updated_at=_now(), **extra)
        self._write()

    def finish(self, status: str, message: str = "", **extra) -> None:
        self.data.update(status=status, stage="done", message=message, updated_at=_now(), finished_at=_now(), **extra)
        self._write()

    def _write(self) -> None:
        try:
            write_json_atomic(self.data, self.path)
        except OSError:
            pass


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _weekday(d8: str) -> bool:
    return datetime.strptime(d8, "%Y%m%d").weekday() < 5


# ------------------------------------------------------------------ 交易日历
def trading_calendar(opts: Options, start8: str, end8: str, log: Log) -> tuple[list[str], str, Optional[MongoReader], pd.DataFrame]:
    """[start8, end8] 的交易日（YYYYMMDD）与来源：Mongo trade_calendar。

    返回 (交易日列表, 来源, Mongo 读连接或 None, 股票基础信息或空表)。Mongo 不可用时列表为空、连接为 None，
    由调用方退回 Tushare trade_cal，再不行只能以行情里出现过的日期为日历。
    """
    basic = pd.DataFrame(columns=["inst", "name", "list_date"])
    if not opts.mongo_uri:
        return [], "none", None, basic
    reader = MongoReader(opts.mongo_uri, opts.mongo_db, opts.mongo_timeout_ms)
    ok, why = reader.check()
    if not ok:
        log(f"  Mongo 不可用（{why}）：交易日历与指数行情改用其它来源")
        reader.close()
        return [], "none", None, basic
    try:
        days = reader.trading_days(_iso(start8), _iso(end8))
        basic = reader.stock_basic()
    except MongoUnavailable as e:
        log(f"  {e}")
        reader.close()
        return [], "none", None, basic
    log(f"  交易日历：Mongo trade_calendar，{len(days)} 个交易日；股票基础信息 {len(basic)} 条")
    return [d.replace("-", "") for d in days], "mongo", reader, basic


def _tushare_calendar(client: TushareClient, start8: str, end8: str, log: Log) -> list[str]:
    try:
        df = client.query("trade_cal", "cal_date,is_open", exchange="SSE", start_date=start8, end_date=end8)
    except TushareError as e:
        log(f"  Tushare trade_cal 不可用（{e.msg}）：交易日历只能用行情里出现过的日期")
        return []
    days = sorted(str(d) for d, o in zip(df["cal_date"], df["is_open"]) if str(o).strip() == "1")
    log(f"  交易日历：Tushare trade_cal，{len(days)} 个交易日")
    return days


# ------------------------------------------------------------------ 对账
def reconcile(layout: Layout, reader: MongoReader, d8: str) -> dict:
    """拿当日收盘价和 Mongo 的 stock_daily_quotes（未复权）比一遍，只读。"""
    part = pd.read_parquet(layout.daily_dir / f"part_{d8}.parquet")
    mine = pd.Series(pd.to_numeric(part["close"], errors="coerce").to_numpy(dtype=float),
                     index=part["ts_code"].astype(str).map(ts_to_inst))
    theirs = reader.stock_closes(_iso(d8))
    both = pd.concat([mine.rename("service"), theirs.rename("mongo")], axis=1).dropna()
    diff = (both["service"] - both["mongo"]).abs()
    bad = both[diff > 0.0051]
    return {
        "date": _iso(d8), "n_service": int(len(mine)), "n_mongo": int(len(theirs)), "n_compared": int(len(both)),
        "n_mismatch": int(len(bad)), "ok": len(both) > 0 and len(bad) <= max(5, int(0.001 * len(both))),
        "checked_at": _now(),
        "examples": [[i, float(r["service"]), float(r["mongo"])] for i, r in bad.head(10).iterrows()],
    }


def _prune_raw(layout: Layout, keep_from8: str) -> None:
    """删掉窗口之前太早的行情分片（已落盘的数据只会被日历覆盖到的部分用到）。"""
    for d in (layout.daily_dir, layout.factor_dir):
        for f in d.glob("part_*.parquet"):
            if _part_date(f) < keep_from8:
                f.unlink(missing_ok=True)


# ------------------------------------------------------------------ 主流程
def _sync(opts: Options, layout: Layout, prog: Progress, run_id: str, log: Log) -> dict:
    today = datetime.now(BJT).date()
    end8 = today.strftime("%Y%m%d")
    state = _load_json(layout.state_dir / "state.json")
    window_start = state.get("window_start") or (today - timedelta(days=opts.history_days)).isoformat()
    start8 = window_start.replace("-", "")
    if not state:
        write_json_atomic({"version": 1, "window_start": window_start, "history_days": opts.history_days,
                           "created_at": _now()}, layout.state_dir / "state.json")
    factor_start = (datetime.strptime(start8, "%Y%m%d") - timedelta(days=FACTOR_LOOKBACK_DAYS)).strftime("%Y%m%d")

    prog.update("calendar", "取交易日历")
    cal_end8 = (today + timedelta(days=FORWARD_DAYS)).strftime("%Y%m%d")
    all_days, source, mongo, basic = trading_calendar(opts, factor_start, cal_end8, log)
    client = TushareClient(opts.tushare_token, pace=opts.tushare_pace, log=log)
    if not all_days:
        all_days = _tushare_calendar(client, factor_start, cal_end8, log)
        if all_days:
            source = "tushare"

    # ---- 行情与复权因子（只拉到今天；多出来的那几天是给"期望日"判断用的）
    known = [d for d in all_days if d <= end8] if all_days else []
    todo = [d for d in known if d >= start8] if known else ([end8] if _weekday(end8) else [])
    target = todo[-1] if todo else ""
    target_day = _iso(target) if target else ""
    prog.update("quotes", f"拉行情：目标日 {target or '无'}", target_date=target_day)
    fetch_parts(client, "daily", DAILY_FIELDS, DAILY_NUMERIC, todo, layout.daily_dir, log)
    factor_todo = [d for d in all_days if d <= end8] or sorted(have_dates(layout.daily_dir))
    fetch_parts(client, "adj_factor", FACTOR_FIELDS, FACTOR_NUMERIC, factor_todo, layout.factor_dir, log)
    have_d, have_f = have_dates(layout.daily_dir), have_dates(layout.factor_dir)
    common = sorted(d for d in have_d & have_f if start8 <= d <= end8)
    if not common:
        raise NotReady("还没有任何交易日的行情")
    t8 = common[-1]
    cal8 = common if not all_days else sorted(set(d for d in all_days if start8 <= d <= t8) | set(common))
    gaps = [d for d in cal8 if d not in common]
    if gaps:
        raise RuntimeError(f"行情有缺口：{len(gaps)} 个交易日没有行情或复权因子（{gaps[:5]} …），请检查 Tushare 调用日志")
    t_day = _iso(t8)
    calendar = [_iso(d) for d in cal8]
    ready = state.get("ready_date") or ""

    if t_day <= ready and not opts.force and (layout.snapshots_dir / f"{t_day}.parquet").exists():
        if target and t8 < target:
            raise NotReady(f"等待 {target_day} 的行情或复权因子（Tushare 尚未发布）；当前可用 {ready}")
        return {"status": "skipped", "ready_date": ready, "target_date": target_day,
                "message": f"{ready} 已是最新，无需重建", "calendar_source": state.get("calendar_source")}
    # 当日已就绪但快照文件丢了，或者指定了 force：落到下面完整重建，顺便把快照补回来

    # ---- 数据集
    build_id = f"{t8}_{run_id}"
    ds = layout.datasets_dir / build_id
    paths = layout.paths(ds, PROJECT_ROOT)
    prog.update("dataset", f"重建数据集 {build_id}")
    bench = None
    if mongo is not None:
        try:
            bench = mongo.index_bars("000300", calendar[0], t_day)
        except MongoUnavailable as e:
            log(f"  {e}")
        if bench is None or bench.empty:
            log("  [警告] Mongo 里没有沪深300的日线，数据集不含基准指数（不影响评分）")
            bench = None
    info = dataset_build.build_dataset(load_parts(layout.daily_dir), load_parts(layout.factor_dir), calendar, ds, bench, log)

    # ---- 扩展字段
    prog.update("ext", "补采扩展字段（流通市值 / ST / 涨跌停价）")
    try:
        statuses = ext.fetch_ext(client, paths, cal8, log)
        ext_info = ext.build_ext(paths, log)
        status = day_status(ds, t_day)
    except Exception:
        shutil.rmtree(ds, ignore_errors=True)
        raise
    note = readiness_message(status, t_day)
    if note:
        shutil.rmtree(ds, ignore_errors=True)
        raise NotReady(note + "（各字段有值比例：" + "，".join(f"{k} {v:.0%}" for k, v in status.items()) + "）")

    # ---- 股票池
    prog.update("pool", "重建股票池")
    try:
        p = PoolParams.from_yaml(opts.pool_config)
        offsets, unknown = poolbuild.listed_offsets(info["first_days"], basic, calendar, p.min_listed_days)
        res = poolbuild.build_pool(paths, offsets, opts.pool_config, log)
        k = calendar.index(t_day)
        sizes = {u: int(res.daily_size[u].iloc[k]) for u in ("pool", "u2", "u3")}

        # ---- 快照
        prog.update("snapshot", "生成特征快照")
        days = snapshot.days_to_build(calendar, calendar[0], opts.recompute_days, opts.keep_days, layout.snapshots_dir)
        written = []
        if days:
            frames = snapshot.load_snapshot_frame(paths, opts.feature_set, days, opts.workers, log)
            written = snapshot.write_snapshots(frames, layout, ds, calendar, opts.feature_set, opts.keep_days, log)
    except Exception:
        shutil.rmtree(ds, ignore_errors=True)
        raise
    if not (layout.snapshots_dir / f"{t_day}.parquet").exists():
        shutil.rmtree(ds, ignore_errors=True)
        raise NotReady(f"{t_day} 全市场没有任何有行情的股票，无法生成快照")

    # ---- 切换 current、落状态
    prog.update("swap", "切换 current")
    prev = state.get("current")
    tmp = layout.current_file.with_name(layout.current_file.name + ".tmp")
    tmp.write_text(build_id, encoding="utf-8")
    tmp.replace(layout.current_file)
    for d in layout.datasets_dir.iterdir():
        if d.is_dir() and d.name not in {build_id, prev}:
            shutil.rmtree(d, ignore_errors=True)
    _prune_raw(layout, (datetime.strptime(factor_start, "%Y%m%d") - timedelta(days=RAW_KEEP_BEHIND_DAYS)).strftime("%Y%m%d"))
    new_state = {
        **state, "version": 1, "window_start": window_start, "history_days": opts.history_days, "ready_date": t_day,
        "current": build_id, "calendar_source": source, "calendar_first": calendar[0], "calendar_last": t_day,
        "n_stocks": info["info"]["n_stocks"], "feature_set": opts.feature_set,
        "pool_config": str(opts.pool_config) if opts.pool_config else "",
        "updated_at": _now(),
    }
    write_json_atomic(new_state, layout.state_dir / "state.json")
    write_json_atomic({"calendar": calendar, "forward": [_iso(d) for d in all_days if d > t8], "source": source,
                       "ready_date": t_day, "window_start": window_start}, layout.state_dir / "calendar.json")
    names = dict(zip(basic["inst"], basic["name"])) if len(basic) else {}
    write_json_atomic({"names": names, "updated_at": _now()}, layout.state_dir / "names.json")

    rec = None
    if opts.reconcile and mongo is not None:
        prog.update("reconcile", "与 Mongo 对账")
        try:
            rec = reconcile(layout, mongo, t8)
            write_json_atomic(rec, layout.state_dir / "reconcile.json")
            log(f"  对账：比较 {rec['n_compared']} 只，收盘价不一致 {rec['n_mismatch']} 只")
        except (MongoUnavailable, OSError, ValueError) as e:
            log(f"  对账失败（不影响评分）：{scrub(str(e))}")

    message = f"{t_day} 已就绪；股票池 {sizes['pool']} 只，U2 {sizes['u2']} 只；快照 {len(written)} 个交易日"
    log(f"完成：{message}")
    return {
        "status": "succeeded", "message": message, "ready_date": t_day, "target_date": target_day, "calendar_source": source,
        "dataset": build_id, "n_stocks": info["info"]["n_stocks"], "sizes": sizes, "snapshots": written,
        "ext": statuses, "st_source": ext_info["st_source"], "listed_date_unknown": unknown,
        "reconcile": {k: rec[k] for k in ("n_compared", "n_mismatch", "ok")} if rec else None,
    }


def run_sync(opts: Options, log: Log = print, trigger: str = "cron") -> tuple[int, dict]:
    """跑一次流水线。返回 (退出码, 结果字典)。退出码：0 成功或无需重建，4 数据未就绪，3 已有流水线在跑，1 失败。"""
    layout = Layout(Path(opts.data_dir))
    for d in (layout.raw_dir, layout.datasets_dir, layout.snapshots_dir, layout.state_dir, layout.reports_dir, layout.tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock, Timeout

    lock = FileLock(str(layout.state_dir / "pipeline.lock"), timeout=1)
    try:
        lock.acquire(timeout=1)
    except Timeout:
        log("已有一次流水线在运行，本次退出")
        return EXIT_BUSY, {"status": "busy"}
    now = datetime.now(BJT)
    # 精确到毫秒：同一秒内连跑两次（比如紧接着 --force）也得是两个不同的运行、两个不同的数据集目录
    run_id = f"{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}"
    prog = Progress(layout.state_dir / "last_run.json", run_id, trigger)
    t0 = time.time()
    log(f"流水线开始（{trigger}）：数据目录 {opts.data_dir}")
    try:
        result = _sync(opts, layout, prog, run_id, log)
        code = EXIT_OK
    except NotReady as e:
        result = {"status": "not_ready", "message": str(e), "target_date": prog.data.get("target_date", "")}
        code = EXIT_NOT_READY
        log(f"[未就绪] {e}")
    except Exception as e:  # noqa: BLE001 - 顶层兜底，把失败原因写进 last_run.json
        msg = scrub(f"{type(e).__name__}: {e}")
        logging.getLogger("pool5d_service.pipeline").exception("流水线失败")
        result = {"status": "failed", "error": msg}
        code = EXIT_ERROR
        log(f"[失败] {msg}")
    finally:
        lock.release()
    result["duration_s"] = round(time.time() - t0, 1)
    result.setdefault("ready_date", _load_json(layout.state_dir / "state.json").get("ready_date"))
    prog.finish(result["status"], result.get("message") or result.get("error", ""), ready_date=result.get("ready_date"),
                target_date=result.get("target_date", ""), duration_s=result["duration_s"], result=result)
    return code, result


def read_status(data_dir: Path) -> dict:
    """数据卷的当前状态（给命令行 status 和 API 进程用）。"""
    layout = Layout(Path(data_dir))
    return {
        "state": _load_json(layout.state_dir / "state.json"),
        "last_run": _load_json(layout.state_dir / "last_run.json"),
        "reconcile": _load_json(layout.state_dir / "reconcile.json"),
        "snapshot_dates": sorted(p.stem for p in layout.snapshots_dir.glob("*.parquet")) if layout.snapshots_dir.exists() else [],
    }
