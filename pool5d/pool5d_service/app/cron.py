"""5 字段 cron（分 时 日 月 周）的解析与下一次触发时间，标准库实现。

支持 ``*`` ``,`` ``-`` ``/``；周字段可以用 0~7（0 和 7 都是周日）或 mon~sun 缩写。
``a/步长`` 等同于 ``a-上限/步长``（标准 cron 的口径）。日与周都受限时按标准 cron 的口径"二者满足其一"，只限了一个时按那一个。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

DOW_NAMES = {"sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}
_MAX_LOOKAHEAD_DAYS = 366 * 5


def _is_int(s: str) -> bool:
    try:
        int(s)
        return True
    except ValueError:
        return False


def _parse_atom(atom: str, lo: int, hi: int, names: dict[str, int] | None) -> tuple[int, int]:
    """单个取值 → (起点, 终点)：数字、名字、区间 a-b、``*``。"""
    if atom == "*":
        return lo, hi
    if "-" in atom:
        a, b = atom.split("-", 1)
        return _parse_atom(a.strip(), lo, hi, names)[0], _parse_atom(b.strip(), lo, hi, names)[1]
    v = names.get(atom.lower()) if names and not _is_int(atom) else None
    if v is None:
        if not _is_int(atom):
            raise ValueError(f"无法识别的取值 {atom!r}")
        v = int(atom)
    if v < lo or v > hi:
        raise ValueError(f"取值超出范围 {lo}~{hi}：{atom}")
    return v, v


def parse_field(field: str, lo: int, hi: int, names: dict[str, int] | None = None) -> tuple[set[int], bool]:
    """返回 (命中集合, 是否为 *)。"""
    field = field.strip()
    if field == "*":
        return set(range(lo, hi + 1)), True
    out: set[int] = set()
    for part in field.split(","):
        body, step = part, 1
        if "/" in part:
            body, s = part.split("/", 1)
            if not _is_int(s) or int(s) < 1:
                raise ValueError(f"步长必须是正整数：/{s}")
            step = int(s)
        start, end = _parse_atom(body.strip(), lo, hi, names)
        if "/" in part and "-" not in body and body.strip() != "*":
            end = hi                # "5/10"：从 5 到字段上限、步长 10（标准 cron 的口径，同 "5-上限/10"）
        if start > end:
            raise ValueError(f"区间起点大于终点：{part.strip()}")
        out.update(range(start, end + 1, step))
    return out, False


@dataclass(frozen=True)
class CronSpec:
    minute: set[int]
    hour: set[int]
    dom: set[int]
    month: set[int]
    dow: set[int]          # 0 = 周日
    dom_any: bool
    dow_any: bool

    def day_matches(self, d: datetime) -> bool:
        if d.month not in self.month:
            return False
        in_dom, in_dow = d.day in self.dom, (d.weekday() + 1) % 7 in self.dow
        if self.dom_any and self.dow_any:
            return True
        if self.dom_any:
            return in_dow
        if self.dow_any:
            return in_dom
        return in_dom or in_dow

    def next_run(self, after: datetime) -> datetime:
        """严格晚于 after 的第一个命中时刻。"""
        day = after.replace(hour=0, minute=0, second=0, microsecond=0)
        hours, minutes = sorted(self.hour), sorted(self.minute)
        for _ in range(_MAX_LOOKAHEAD_DAYS):
            if day.month in self.month and self.day_matches(day):
                for h in hours:
                    for m in minutes:
                        t = day + timedelta(hours=h, minutes=m)
                        if t > after:
                            return t
            day += timedelta(days=1)
        raise ValueError("cron 表达式在 5 年内没有命中时刻")


def parse_cron(expr: str) -> CronSpec:
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError("cron 表达式必须是 5 个字段：分 时 日 月 周")
    minute, _ = parse_field(parts[0], 0, 59)
    hour, _ = parse_field(parts[1], 0, 23)
    dom, dom_any = parse_field(parts[2], 1, 31)
    month, _ = parse_field(parts[3], 1, 12)
    dow, dow_any = parse_field(parts[4], 0, 7, DOW_NAMES)
    dow = {0 if d == 7 else d for d in dow}
    return CronSpec(minute, hour, dom, month, dow, dom_any, dow_any)
