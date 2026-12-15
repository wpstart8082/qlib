"""数据卷里的目录约定（容器内是 /data）。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pool5d.config import Paths

CURRENT = "CURRENT"          # datasets/CURRENT：文本文件，内容是当前数据集目录名


@dataclass(frozen=True)
class Layout:
    data_dir: Path

    # ---- 原始层（持久保存，按日分片，可断点续传）
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def daily_dir(self) -> Path:
        return self.raw_dir / "daily"

    @property
    def factor_dir(self) -> Path:
        return self.raw_dir / "adj_factor"

    @property
    def ext_raw_dir(self) -> Path:
        return self.raw_dir / "ext_raw"

    # ---- 每次重建的数据集
    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def current_file(self) -> Path:
        return self.datasets_dir / CURRENT

    def current_dataset(self) -> Path | None:
        """current 指向的数据集目录；没有或目录不完整时返回 None。"""
        f = self.current_file
        if not f.exists():
            return None
        d = self.datasets_dir / f.read_text(encoding="utf-8").strip()
        return d if (d / "calendars" / "day.txt").exists() else None

    # ---- 产物
    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def pool_dir(self) -> Path:
        return self.data_dir / "pool"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "state"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    def paths(self, dataset_dir: Path, repo_root: Path) -> Paths:
        """pool5d 的路径对象：数据集目录 = base_dir = ext_dir（服务只有一个目录，不需要镜像）。"""
        return Paths(
            repo_root=repo_root,
            base_dir=dataset_dir,
            data_root=self.data_dir,
            ext_dir=dataset_dir,
            ext_raw_dir=self.ext_raw_dir,
            feature_dir=self.data_dir / "features",
            pool_dir=self.pool_dir,
            outputs_dir=self.data_dir / "outputs",
        )
