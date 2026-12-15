"""扩展字段：流通市值 / 换手率 / 涨跌停价 / ST 标记。

流程与 pool5d.data_ext 的 fetch + build 相同，直接复用它的函数；只有两处不同：

- 客户端由调用方给（token 来自服务自己的环境变量，不是 base.yaml 里那个 .env 文件）；
- 不做 mirror_base：服务只有一个数据目录，行情 bin 已经直接写在这里了。

原始分片放在数据卷的 raw/ext_raw 下，跨日复用；bin 写在当次重建的数据集目录里。
"""
from __future__ import annotations

import json
import time
from typing import Callable, Sequence

from pool5d.config import Paths
from pool5d.data_ext import (
    DAILY_BASIC_FIELDS,
    DAILY_BASIC_NUMERIC,
    STK_LIMIT_FIELDS,
    build_ext_bins,
    classify,
    fetch_by_date,
    fetch_namechange,
    fetch_stock_st,
    fill_date_gaps,
    load_ext_tables,
    read_calendar,
    read_instruments,
    resolve_st_days,
)
from pool5d.tushare_api import TushareClient, TushareError, TusharePermissionError

Log = Callable[[str], None]


def fetch_ext(client: TushareClient, paths: Paths, dates: Sequence[str], log: Log = print) -> dict[str, str]:
    """补采 daily_basic / stk_limit / stock_st，各接口互不阻断（与 cmd_fetch 相同的容错）。dates 用 YYYYMMDD。"""
    pdir_root = paths.ext_raw_dir
    statuses: dict[str, str] = {}
    for name, fields, numeric in (
        ("daily_basic", DAILY_BASIC_FIELDS, DAILY_BASIC_NUMERIC),
        ("stk_limit", STK_LIMIT_FIELDS, ["pre_close", "up_limit", "down_limit"]),
    ):
        pdir = pdir_root / name
        try:
            table = fetch_by_date(client, name, fields, numeric, dates, pdir, log=log)
            table = fill_date_gaps(client, name, fields, numeric, table, pdir, paths.base_dir, log=log)
            statuses[name] = f"完成：{len(table)} 行（含缺口补采）"
        except TusharePermissionError as e:
            statuses[name] = f"无权限：{e.msg}"
        except TushareError as e:
            statuses[name] = f"中断（可断点续传）：{e.msg}"
        log(f"  [{name}] {statuses[name]}")
    try:
        st = fetch_stock_st(client, dates, pdir_root / "stock_st", log=log)
        if not len(st):
            raise TusharePermissionError("stock_st 返回 0 行")
        lo, hi = min(st["trade_date"].astype(str)), max(st["trade_date"].astype(str))
        statuses["stock_st"] = f"完成：{len(st)} 行，覆盖 {lo} ~ {hi}"
    except TusharePermissionError as e:
        statuses["stock_st"] = f"无权限：{e.msg}；改用 namechange 从历史简称推导"
        log(f"  [stock_st] {statuses['stock_st']}")
        insts = [i[0] for i in read_instruments(paths.base_dir) if classify(i[0]) == "stock"]
        try:
            nc = fetch_namechange(client, insts, pdir_root / "namechange", log=log)
            statuses["namechange"] = f"完成：{len(nc)} 行" if len(nc) else "无数据"
        except TushareError as e:
            statuses["namechange"] = f"中断：{e.msg}"
    log("  补采汇总：" + json.dumps(statuses, ensure_ascii=False))
    out = pdir_root / "fetch_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8")
    return statuses


def build_ext(paths: Paths, log: Log = print) -> dict:
    """把补采表写成扩展字段 bin（每次全量重建）。缺 daily_basic 或 stk_limit 时抛 RuntimeError。"""
    tables = load_ext_tables(paths.ext_raw_dir)
    if not len(tables["daily_basic"]) or not len(tables["stk_limit"]):
        raise RuntimeError("扩展数据尚未补采（daily_basic / stk_limit 没有数据）")
    t0 = time.time()
    cal_idx = {d.replace("-", ""): i for i, d in enumerate(read_calendar(paths.ext_dir))}
    st_days, st_cov, st_source = resolve_st_days(paths.ext_raw_dir, cal_idx, log=log)
    if st_source == "none":
        log("  警告：没有 ST 数据，不会生成 is_st 字段，股票池的'非ST'条件无法执行")
    log(f"  ST 数据源：{st_source}，ST 股票·日 {len(st_days)}，覆盖日历下标 {st_cov}")
    written = build_ext_bins(paths.ext_dir, tables, st_days, st_cov, log=log)
    summary = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "calendar_last": read_calendar(paths.ext_dir)[-1],
        "st_source": st_source,
        "rows": {k: int(len(v)) for k, v in tables.items()},
        "written": written,
    }
    (paths.ext_dir / "_ext_meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"  扩展字段 bin 写完，耗时 {time.time() - t0:.0f}s")
    return {"st_source": st_source, "written": written, "rows": summary["rows"]}
