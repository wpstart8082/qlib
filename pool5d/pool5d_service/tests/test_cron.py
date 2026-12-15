"""cron 表达式解析与下一次触发时间。"""
from __future__ import annotations

import unittest
from datetime import datetime

from pool5d_service.app.cron import DOW_NAMES, parse_cron, parse_field


class TestParseField(unittest.TestCase):
    def test_star(self):
        self.assertEqual(parse_field("*", 0, 59), (set(range(60)), True))

    def test_single_list_range(self):
        self.assertEqual(parse_field("5", 0, 59), ({5}, False))
        self.assertEqual(parse_field("1,3,5", 0, 59), ({1, 3, 5}, False))
        self.assertEqual(parse_field("10-14", 0, 59), ({10, 11, 12, 13, 14}, False))
        self.assertEqual(parse_field(" 10-14 , 20 ", 0, 59), ({10, 11, 12, 13, 14, 20}, False))   # 允许空白

    def test_step(self):
        self.assertEqual(parse_field("*/15", 0, 59), ({0, 15, 30, 45}, False))
        self.assertEqual(parse_field("5-20/5", 0, 59), ({5, 10, 15, 20}, False))
        self.assertEqual(parse_field("5-20/3", 0, 59), ({5, 8, 11, 14, 17, 20}, False))
        self.assertEqual(parse_field("0/20", 0, 59), ({0, 20, 40}, False))                        # "a/步长" = a 到上限
        self.assertEqual(parse_field("5/10", 0, 59), ({5, 15, 25, 35, 45, 55}, False))
        self.assertEqual(parse_field("10/5", 1, 12, None), ({10}, False))                          # 小时字段里 10/5 只有 10 点

    def test_names(self):
        self.assertEqual(parse_field("mon-fri", 0, 7, DOW_NAMES), ({1, 2, 3, 4, 5}, False))
        self.assertEqual(parse_field("MON", 0, 7, DOW_NAMES), ({1}, False))
        self.assertEqual(parse_field("sun", 0, 7, DOW_NAMES), ({0}, False))
        self.assertEqual(parse_field("0,7", 0, 7, DOW_NAMES), ({0, 7}, False))

    def test_errors(self):
        cases = {
            "60": "取值超出范围",
            "5-1": "区间起点大于终点",
            "a": "无法识别的取值",
            "": "无法识别的取值",
            "*/0": "步长必须是正整数",
            "1/x": "步长必须是正整数",
            "*/2x": "步长必须是正整数",
            "1,,2": "无法识别的取值",
        }
        for field, msg in cases.items():
            with self.subTest(field=field), self.assertRaises(ValueError) as cm:
                parse_field(field, 0, 59)
            self.assertIn(msg, str(cm.exception))


class TestParseCron(unittest.TestCase):
    def test_default_schedule(self):
        spec = parse_cron("0 17 * * mon-fri")
        self.assertEqual((spec.minute, spec.hour, spec.month), ({0}, {17}, set(range(1, 13))))
        self.assertEqual(spec.dow, {1, 2, 3, 4, 5})
        self.assertTrue(spec.dom_any)                              # 日不限 → 按周字段判断
        self.assertFalse(spec.dow_any)

    def test_seven_is_sunday(self):
        self.assertEqual(parse_cron("0 9 * * 0,7").dow, {0})
        self.assertEqual(parse_cron("0 9 * * sun").dow, {0})

    def test_both_dom_and_dow_restricted_is_either(self):
        spec = parse_cron("0 0 1 * mon")
        self.assertFalse(spec.dom_any or spec.dow_any)
        self.assertTrue(spec.day_matches(datetime(2024, 7, 1)))      # 周一，也是 1 号
        self.assertTrue(spec.day_matches(datetime(2024, 6, 3)))      # 周一
        self.assertTrue(spec.day_matches(datetime(2024, 6, 1)))      # 1 号（周六）
        self.assertFalse(spec.day_matches(datetime(2024, 6, 4)))

    def test_errors(self):
        for expr in ("40 17 * *", "40 17 * * * *", "a b c d e", "60 17 * * *", "40 24 * * *", "0 0 0 * *", "0 0 * 13 *",
                     "0 0 * * 8", "0 0 32 * *"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                parse_cron(expr)


class TestNextRun(unittest.TestCase):
    """2024-05-10 是周五，2024-05-13 是周一。"""

    def at(self, *hm):
        return datetime(2024, 5, 10, *hm)

    def test_same_day_and_strictly_later(self):
        spec = parse_cron("0 9 * * *")
        self.assertEqual(spec.next_run(self.at(8, 59, 59)), datetime(2024, 5, 10, 9, 0))
        self.assertEqual(spec.next_run(self.at(9, 0)), datetime(2024, 5, 11, 9, 0))          # 恰好在时刻上不算
        self.assertEqual(spec.next_run(self.at(9, 0, 30)), datetime(2024, 5, 11, 9, 0))

    def test_default_schedule_skips_weekend(self):
        spec = parse_cron("0 17 * * mon-fri")
        self.assertEqual(spec.next_run(self.at(9, 0)), datetime(2024, 5, 10, 17, 0))
        self.assertEqual(spec.next_run(self.at(17, 0)), datetime(2024, 5, 13, 17, 0))
        self.assertEqual(spec.next_run(datetime(2024, 5, 11, 12, 0)), datetime(2024, 5, 13, 17, 0))   # 周六

    def test_every_day_including_weekend(self):
        spec = parse_cron("0 16 * * *")
        self.assertEqual(spec.next_run(self.at(16, 0)), datetime(2024, 5, 11, 16, 0))

    def test_lists_and_steps(self):
        spec = parse_cron("*/15 9-11 * * mon-fri")
        self.assertEqual(spec.next_run(self.at(9, 16)), datetime(2024, 5, 10, 9, 30))
        self.assertEqual(spec.next_run(self.at(11, 15)), datetime(2024, 5, 10, 11, 30))
        self.assertEqual(spec.next_run(self.at(11, 45)), datetime(2024, 5, 13, 9, 0))
        spec = parse_cron("0 9,15 * * *")
        self.assertEqual(spec.next_run(self.at(9, 0)), datetime(2024, 5, 10, 15, 0))

    def test_month_and_day_of_month(self):
        self.assertEqual(parse_cron("0 0 31 * *").next_run(datetime(2024, 1, 15, 10, 0)), datetime(2024, 1, 31))
        self.assertEqual(parse_cron("0 0 31 * *").next_run(datetime(2024, 2, 1, 0, 0)), datetime(2024, 3, 31))   # 2 月没有 31 号
        self.assertEqual(parse_cron("0 0 31 * *").next_run(datetime(2024, 3, 31, 0, 0)), datetime(2024, 5, 31))  # 4 月也没有
        self.assertEqual(parse_cron("0 0 * 2 *").next_run(datetime(2024, 3, 1, 0, 0)), datetime(2025, 2, 1))

    def test_day_of_week_names(self):
        self.assertEqual(parse_cron("0 9 * * sun").next_run(datetime(2024, 5, 13, 10, 0)), datetime(2024, 5, 19, 9, 0))
        self.assertEqual(parse_cron("0 9 * * 0,7").next_run(datetime(2024, 5, 13, 10, 0)), datetime(2024, 5, 19, 9, 0))
        self.assertEqual(parse_cron("0 9 1 * mon").next_run(datetime(2024, 5, 10, 12, 0)), datetime(2024, 5, 13, 9, 0))
        self.assertEqual(parse_cron("9/10 8 * * *").next_run(datetime(2024, 5, 10, 8, 19)), datetime(2024, 5, 10, 8, 29))

    def test_never_matches(self):
        with self.assertRaises(ValueError):
            parse_cron("0 0 30 2 *").next_run(datetime(2024, 1, 1))                              # 2 月没有 30 号


if __name__ == "__main__":
    unittest.main()
