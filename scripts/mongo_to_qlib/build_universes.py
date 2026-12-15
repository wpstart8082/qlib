"""Build qlib universe (instruments) files from mongo index-components snapshots.

Sources:
    earnings_cycle_index_components : 6 宽基 (沪深300/中证500/中证1000/上证50/科创50/创业板指)
    csi_index_components            : ETF 跟踪指数（中证100 等）

Reads instruments/all.txt from the dumped qlib dir to attach each member's
start/end range, so the universe files follow the official cn_data format:
    INSTRUMENT<TAB>start<TAB>end

Usage:
    python build_universes.py --qlib-dir E:/AIProject/Qlib/data/mongo_extract/qlib_cn_raw_20261210
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pymongo

# ts_code -> universe 文件名（无后缀）
WIDE_BASE = {
    "000300.SH": "csi300",
    "000905.SH": "csi500",
    "000852.SH": "csi1000",
    "000016.SH": "csi50",
    "000688.SH": "kc50",
    "399006.SZ": "cyb100",
}
CSI_EXTRA = {
    "000903.SH": "csi100",  # 中证100
}


def to_qlib_code(ts_code: str) -> str:
    code, market = ts_code.split(".")
    return f"{market.lower()}{code}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlib-dir", required=True, type=Path)
    parser.add_argument("--mongo-uri", default=None)
    parser.add_argument("--db", default=None)
    args = parser.parse_args()

    import extract_mongo_to_qlib as ex

    env = ex.read_env_defaults()
    uri = (args.mongo_uri or env["uri"]).replace("mongodb:27017", "127.0.0.1:27017")
    dbname = args.db or env["db"]
    client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=10000)
    db = client[dbname]

    all_txt = args.qlib_dir / "instruments" / "all.txt"
    ranges = {}
    for line in all_txt.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 3:
            ranges[parts[0].upper()] = (parts[1], parts[2])
    print(f"all.txt instruments: {len(ranges)}")

    def latest_snapshot(coll, ts_code: str):
        doc = coll.find_one({"ts_code": ts_code}, sort=[("weight_date", -1)])
        if not doc or not doc.get("members"):
            return None, None
        return doc["members"], doc["weight_date"]

    def write_universe(name: str, members, weight_date: str) -> None:
        lines = []
        for m in sorted(members):
            qcode = to_qlib_code(m).upper()
            if qcode in ranges:
                s, e = ranges[qcode]
                lines.append(f"{qcode}\t{s}\t{e}")
        path = args.qlib_dir / "instruments" / f"{name}.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"  {name}: {len(members)} members -> {len(lines)} in all.txt ({weight_date})")

    def run(coll, mapping: dict, label: str) -> None:
        print(f"{label}:")
        for ts_code, name in sorted(mapping.items(), key=lambda kv: kv[1]):
            members, wd = latest_snapshot(coll, ts_code)
            if not members:
                print(f"  {name}: SKIP (no snapshot for {ts_code})")
                continue
            write_universe(name, members, wd)

    run(db["earnings_cycle_index_components"], WIDE_BASE, "宽基指数成分")
    run(db["csi_index_components"], CSI_EXTRA, "中证成分指数")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    sys.exit(main())
