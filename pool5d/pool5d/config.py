"""配置加载：所有路径集中在 configs/base.yaml，代码里不散落硬编码路径。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent          # E:/AIProject/Qlib/pool5d
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "base.yaml"
POOL_CONFIG = CONFIG_DIR / "pool_definition.yaml"


def load_yaml(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp) or {}


def load_config(path: Optional[Path | str] = None) -> dict:
    return load_yaml(path or DEFAULT_CONFIG)


def load_pool_params(path: Optional[Path | str] = None) -> dict:
    return load_yaml(path or POOL_CONFIG)


@dataclass(frozen=True)
class Paths:
    """由 base.yaml 的 paths 段展开的常用目录。"""

    repo_root: Path
    base_dir: Path
    data_root: Path
    ext_dir: Path
    ext_raw_dir: Path
    feature_dir: Path
    pool_dir: Path
    outputs_dir: Path

    @property
    def calendar_file(self) -> Path:
        return self.base_dir / "calendars" / "day.txt"

    @property
    def instruments_file(self) -> Path:
        return self.base_dir / "instruments" / "all.txt"

    @property
    def mlruns_dir(self) -> Path:
        return self.outputs_dir / "mlruns"

    @property
    def ledger_dir(self) -> Path:
        return self.outputs_dir / "ledger"

    @property
    def report_dir(self) -> Path:
        return self.outputs_dir / "reports"

    @property
    def scores_dir(self) -> Path:
        return self.outputs_dir / "scores"

    @property
    def production_dir(self) -> Path:
        return self.outputs_dir / "production"

    @property
    def data_report_dir(self) -> Path:
        return self.data_root / "reports"


def load_paths(cfg: Optional[dict] = None) -> Paths:
    cfg = cfg or load_config()
    p = cfg["paths"]
    return Paths(
        repo_root=Path(p["repo_root"]),
        base_dir=Path(p["base_dir"]),
        data_root=Path(p["data_root"]),
        ext_dir=Path(p["ext_dir"]),
        ext_raw_dir=Path(p["ext_raw_dir"]),
        feature_dir=Path(p["feature_dir"]),
        pool_dir=Path(p["pool_dir"]),
        outputs_dir=Path(p["outputs_dir"]),
    )
