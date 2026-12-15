"""快照读取（SnapshotStore）：索引、缓存与失效、日历与状态。"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import pandas as pd

from pool5d_service.app import snapshots
from pool5d_service.app.snapshots import SnapshotStore, normalize_date
from pool5d_service.tests.helpers import INSTS, ServiceCase, make_frame, write_snapshot, write_state

DAYS = ["2024-05-08", "2024-05-09", "2024-05-10", "2024-05-13", "2024-05-14", "2024-05-15", "2024-05-16", "2024-05-17"]


def _set_mtime(path: Path, delta_ns: int) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns + delta_ns, st.st_mtime_ns + delta_ns))


class TestNormalizeDate(unittest.TestCase):
    def test_accepted_forms(self):
        for raw in ("2026-12-12", "20261212", "2026/12/12", " 2026-12-12 "):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_date(raw), "2026-12-12")

    def test_rejected_forms(self):
        for raw in ("2026-5-9", "202612", "2026-12", "abc", "", None, "2026-12-12-01"):
            with self.subTest(raw=raw), self.assertRaises(ValueError) as cm:
                normalize_date(raw)
            self.assertIn("日期格式应为 YYYY-MM-DD", str(cm.exception))
        for raw in ("2026-02-30", "2026-13-01", "20260230"):
            with self.subTest(raw=raw), self.assertRaises(ValueError) as cm:
                normalize_date(raw)
            self.assertIn("不是合法日期", str(cm.exception))


class SnapshotCase(ServiceCase):
    def setUp(self):
        super().setUp()
        self.s = self.settings()
        self.store = SnapshotStore(self.s.snapshots_dir, self.s.state_dir)

    def write(self, day: str, seed: int = 0):
        return write_snapshot(self.s.data_dir, day, seed=seed)


class TestIndex(SnapshotCase):
    def test_empty_store(self):
        self.assertEqual(self.store.dates(), [])
        self.assertIsNone(self.store.latest())
        self.assertFalse(self.store.has(DAYS[0]))
        self.assertEqual((self.store.trading_days(), self.store.names(), self.store.state()), ([], {}, {}))
        self.assertEqual(self.store.calendar_info(), {"calendar": [], "forward": [], "source": ""})
        with self.assertRaises(FileNotFoundError):
            self.store.load(DAYS[0])

    def test_dates_sorted_and_latest(self):
        self.write(DAYS[2])
        self.write(DAYS[0])
        self.assertEqual(self.store.dates(), [DAYS[0], DAYS[2]])
        self.assertEqual(self.store.latest(), DAYS[2])
        self.assertTrue(self.store.has(DAYS[0]))
        self.assertFalse(self.store.has(DAYS[1]))

    def test_only_parquet_with_sidecar_counts(self):
        self.write(DAYS[0])
        # 流水线先写临时文件再替换：只有 parquet（名单还没写完）的那一天不算就绪
        make_frame().reset_index().to_parquet(self.s.snapshots_dir / f"{DAYS[1]}.parquet")
        make_frame().reset_index().to_parquet(self.s.snapshots_dir / f"{DAYS[3]}.parquet.tmp")
        self.store.refresh(force=True)
        self.assertEqual(self.store.dates(), [DAYS[0]])
        self.assertEqual(json.loads((self.s.snapshots_dir / f"{DAYS[0]}.json").read_text(encoding="utf-8"))["date"], DAYS[0])
        self.assertEqual(self.store.meta(DAYS[2]), {})                       # 没有这一天的名单
        self.assertEqual(self.store.meta(DAYS[1]), {})

    def test_refresh_is_throttled_unless_forced(self):
        self.write(DAYS[0])
        self.assertEqual(self.store.dates(), [DAYS[0]])
        self.write(DAYS[1])
        self.assertEqual(self.store.dates(), [DAYS[0]])                      # 2 秒内不重新列目录
        self.store.refresh(force=True)
        self.assertEqual(self.store.dates(), [DAYS[0], DAYS[1]])
        for p in (self.s.snapshots_dir / f"{DAYS[1]}.parquet", self.s.snapshots_dir / f"{DAYS[1]}.json"):
            p.unlink()
        self.assertEqual(self.store.dates(), [DAYS[0], DAYS[1]])
        self.store.refresh(force=True)
        self.assertEqual(self.store.dates(), [DAYS[0]])


class TestLoadAndCache(SnapshotCase):
    def test_load_returns_frame_and_meta(self):
        write_snapshot(self.s.data_dir, DAYS[0], pool=["SH600004"], u2=["SH600001"])
        df, meta = self.store.load(DAYS[0])
        pd.testing.assert_frame_equal(df, make_frame(), check_names=False)
        self.assertEqual(df.index.name, "instrument")
        self.assertEqual((meta["date"], meta["pool"], meta["u2"], meta["n_rows"]), (DAYS[0], ["SH600004"], ["SH600001"], len(INSTS)))

    def test_index_is_sorted(self):
        frame = make_frame().iloc[::-1]                                      # 倒序写的
        self.write(DAYS[0])
        frame.reset_index().to_parquet(self.s.snapshots_dir / f"{DAYS[0]}.parquet")
        self.store.refresh(force=True)
        self.assertEqual(self.store.load(DAYS[0])[0].index.tolist(), list(frame.index[::-1]))

    def test_cache_hit_returns_the_same_object(self):
        self.write(DAYS[0])
        first = self.store.load(DAYS[0])[0]
        self.assertIs(self.store.load(DAYS[0])[0], first)
        self.assertEqual(len(self.store._cache), 1)

    def test_cache_invalidated_by_file_mtime(self):
        self.write(DAYS[0], seed=1)
        first = self.store.load(DAYS[0])[0]
        self.write(DAYS[0], seed=2)                                          # 流水线重算了这一天
        _set_mtime(self.s.snapshots_dir / f"{DAYS[0]}.parquet", 1_000_000_000)   # 不依赖文件系统的时间精度
        second = self.store.load(DAYS[0])[0]
        self.assertIsNot(second, first)
        pd.testing.assert_frame_equal(second, make_frame(seed=2), check_names=False)

    def test_lru_keeps_six_days(self):
        for d in DAYS[:7]:
            self.write(d)
        objs = {d: self.store.load(d)[0] for d in DAYS[:7]}
        self.assertEqual(list(self.store._cache), DAYS[1:7])                # 最早的一天被挤出
        again = self.store.load(DAYS[0])[0]
        self.assertIsNot(again, objs[DAYS[0]])
        self.assertEqual(list(self.store._cache), DAYS[2:7] + [DAYS[0]])

    def test_missing_file_clears_cache_entry(self):
        self.write(DAYS[0])
        self.store.load(DAYS[0])
        (self.s.snapshots_dir / f"{DAYS[0]}.parquet").unlink()
        with self.assertRaises(FileNotFoundError):
            self.store.load(DAYS[0])
        self.assertNotIn(DAYS[0], self.store._cache)

    def test_corrupt_sidecar_still_loads_the_frame(self):
        self.write(DAYS[0])
        (self.s.snapshots_dir / f"{DAYS[0]}.json").write_text("{", encoding="utf-8")
        df, meta = self.store.load(DAYS[0])
        self.assertEqual(len(df), len(INSTS))
        self.assertEqual(meta, {})

    def test_refresh_drops_dates_that_no_longer_exist(self):
        self.write(DAYS[0])
        self.write(DAYS[1])
        self.store.load(DAYS[0])
        for p in self.s.snapshots_dir.glob(f"{DAYS[1]}.*"):
            p.unlink()
        self.store.refresh(force=True)
        self.assertEqual(self.store.dates(), [DAYS[0]])


class TestDefaultSheetCache(SnapshotCase):
    def test_hit_invalidation_by_mtime_and_by_reload(self):
        self.write(DAYS[0])
        self.store.load(DAYS[0])
        out, ctx = pd.DataFrame({"score": [0.5]}), {"pool_size": 4}
        self.assertIsNone(self.store.default_sheet(DAYS[0], "v1"))
        self.store.put_default_sheet(DAYS[0], "v1", out, ctx)
        hit = self.store.default_sheet(DAYS[0], "v1")
        self.assertIs(hit[0], out)
        self.assertIs(hit[1], ctx)
        self.assertIsNone(self.store.default_sheet(DAYS[0], "v2"))           # 换了模型版本就要重算
        self.assertIsNone(self.store.default_sheet(DAYS[1], "v1"))

        _set_mtime(self.s.snapshots_dir / f"{DAYS[0]}.parquet", 1_000_000_000)
        self.assertIsNone(self.store.default_sheet(DAYS[0], "v1"))           # 快照文件被改写过
        self.assertNotIn((DAYS[0], "v1"), self.store._sheets)

        self.store.put_default_sheet(DAYS[0], "v1", out, ctx)
        for d in DAYS[1:7]:                                                  # 让这一天的特征表被挤出缓存
            self.write(d)
            self.store.load(d)
        self.assertNotIn(DAYS[0], self.store._cache)
        self.store.load(DAYS[0])                                             # 重新读盘：旧的打分表作废
        self.assertIsNone(self.store.default_sheet(DAYS[0], "v1"))

    def test_sheet_cache_is_bounded(self):
        for i in range(snapshots.CACHE_SIZE + 2):
            self.store.put_default_sheet(DAYS[0], f"v{i}", pd.DataFrame(), {})
        self.assertEqual(len(self.store._sheets), snapshots.CACHE_SIZE)
        self.assertEqual(sorted(k[1] for k in self.store._sheets), [f"v{i}" for i in range(2, snapshots.CACHE_SIZE + 2)])


class TestStateAndCalendar(SnapshotCase):
    def test_missing_state_dir(self):
        self.assertEqual((self.store.trading_days(), self.store.names(), self.store.state(), self.store.calendar_info()),
                         ([], {}, {}, {"calendar": [], "forward": [], "source": ""}))

    def test_calendar_is_read_even_without_snapshots_dir(self):
        # 初始化还没跑完时快照目录不存在：调度器算"期望就绪日"靠的是这份日历，必须读得到
        write_state(self.s.data_dir, DAYS[:3], forward=[DAYS[3], DAYS[4]])
        self.assertFalse(self.s.snapshots_dir.exists())
        self.assertEqual(self.store.trading_days(), DAYS[:5])
        self.assertIsNone(self.store.latest())

    def test_trading_days_is_calendar_plus_forward(self):
        write_state(self.s.data_dir, DAYS[1:4], forward=[DAYS[4], DAYS[3], DAYS[5]])      # 有重叠、乱序
        self.assertEqual(self.store.trading_days(), DAYS[1:6])

    def test_names_state_and_calendar_info(self):
        write_state(self.s.data_dir, DAYS[:3], forward=[DAYS[3]], ready_date=DAYS[2], names={"SH600000": "浦发银行"})
        self.assertEqual(self.store.names(), {"SH600000": "浦发银行"})
        self.assertEqual(self.store.state(), {"version": 1, "ready_date": DAYS[2]})
        self.assertEqual(self.store.calendar_info(), {"calendar": DAYS[:3], "forward": [DAYS[3]], "source": "test"})
        self.assertEqual(self.store.trading_days(), DAYS[:4])

    def test_state_changes_show_up_after_refresh(self):
        self.write(DAYS[0])
        write_state(self.s.data_dir, DAYS[:2])
        self.assertEqual((self.store.state()["ready_date"], self.store.trading_days()), (DAYS[1], DAYS[:2]))
        write_state(self.s.data_dir, DAYS[:3])                                # 流水线跑完了新的一天
        self.assertEqual(self.store.state()["ready_date"], DAYS[1])          # 没到重扫间隔：还是旧的
        self.store.refresh(force=True)
        self.assertEqual((self.store.state()["ready_date"], self.store.trading_days()), (DAYS[2], DAYS[:3]))

    def test_no_throttle_before_the_first_snapshot(self):
        # 快照目录还是空的（初始化进行中）：每次都重新读，第一份快照一落盘就能被发现
        write_state(self.s.data_dir, DAYS[:1])
        self.assertIsNone(self.store.latest())
        write_state(self.s.data_dir, DAYS[:2])
        self.assertEqual(self.store.state()["ready_date"], DAYS[1])
        self.write(DAYS[0])
        self.assertEqual(self.store.latest(), DAYS[0])

    def test_corrupt_state_files(self):
        write_state(self.s.data_dir, DAYS[:2])
        for name in ("calendar.json", "state.json", "names.json"):
            (self.s.state_dir / name).write_text("not json", encoding="utf-8")
        self.store.refresh(force=True)
        self.assertEqual((self.store.trading_days(), self.store.state(), self.store.names()), ([], {}, {}))

    def test_store_works_before_ensure_dirs(self):
        store = SnapshotStore(self.root / "elsewhere" / "snapshots", self.root / "elsewhere" / "state")
        self.assertEqual((store.dates(), store.latest(), store.trading_days()), ([], None, []))


if __name__ == "__main__":
    unittest.main()
