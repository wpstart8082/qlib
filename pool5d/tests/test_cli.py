"""命令行解析：子命令各自的参数与 --config 的位置。"""

import unittest

from pool5d.__main__ import build_parser


class TestCli(unittest.TestCase):
    def test_data_ext_build(self):
        args = build_parser().parse_args(["data-ext", "build"])
        self.assertEqual(args.command, "data-ext")
        self.assertEqual(args.action, "build")
        self.assertIsNone(getattr(args, "config", None))

    def test_config_before_or_after_subcommand(self):
        before = build_parser().parse_args(["--config", "a.yaml", "run", "x.yaml"])
        after = build_parser().parse_args(["run", "x.yaml", "--config", "a.yaml"])
        self.assertEqual(before.config, "a.yaml")
        self.assertEqual(after.config, "a.yaml")

    def test_run_experiments_list_is_separate_from_config(self):
        args = build_parser().parse_args(["run", "x.yaml", "y.yaml", "--include-test", "--workers", "2"])
        self.assertEqual(args.experiments, ["x.yaml", "y.yaml"])
        self.assertIsNone(getattr(args, "config", None))
        self.assertTrue(args.include_test)
        self.assertEqual(args.workers, 2)

    def test_baseline_and_features(self):
        args = build_parser().parse_args(["baseline", "--periods", "V1", "--seeds", "10", "--jobs", "2"])
        self.assertEqual((args.command, args.periods, args.seeds, args.jobs), ("baseline", "V1", 10, 2))
        args = build_parser().parse_args(["features", "build", "--feature-set", "f158"])
        self.assertEqual((args.command, args.action, args.feature_set), ("features", "build", "f158"))
        args = build_parser().parse_args(["baseline", "--periods", "TEST", "--include-test"])
        self.assertTrue(args.include_test)
        args = build_parser().parse_args(["validate"])
        self.assertEqual(args.command, "validate")
        self.assertIsNone(args.checks)

    def test_pool(self):
        args = build_parser().parse_args(["pool", "--no-write"])
        self.assertEqual(args.command, "pool")
        self.assertTrue(args.no_write)


if __name__ == "__main__":
    unittest.main()
