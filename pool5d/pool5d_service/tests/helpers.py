"""服务测试共用的夹具：临时目录配置、假模型包、假特征快照。不访问网络，不需要 qlib 数据。"""
from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]        # pool5d/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pool5d.models import BaseModel  # noqa: E402

INSTS = ["SH600000", "SH600001", "SH600004", "SH600519", "SZ000001", "SZ000002", "SZ300750", "SZ300759"]
# add_context 需要的全部基础列 + 几个普通特征
BASE_COLS = ["X_RET5", "X_RET20", "X_TURN", "X_VR", "X_LNMV", "X_LNAMT"]
FEAT_COLS = BASE_COLS + ["KMID", "KLEN", "ROC60"]
MODEL_COLS = ["KMID", "KLEN", "ROC60", "X_RET5", "X_TURN", "X_LNMV", "P_RANK_RET5", "P_RANK_TURN", "P_RANK_LNMV"]
DETAIL_COLS = ["close", "open", "amount", "circ_mv", "pct_chg", "ret3", "amt20"]


class StubModel(BaseModel):
    """确定性桩模型：分数 = 特征线性组合。走真实的 BaseModel.save / load（joblib）。"""

    def __init__(self, weights: Sequence[float], seed: int = 0):
        super().__init__(seed=seed, n_jobs=1)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.fitted = True

    def _fit(self, X, y, X_valid, y_valid, sample_weight):  # pragma: no cover - 测试里不训练
        return {}

    def _predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.weights


class ServiceCase(unittest.TestCase):
    """每个测试一个临时目录；结束时关掉日志 handler（Windows 上文件句柄不关临时目录删不掉）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        # 清理按后进先出执行：先注册删目录、后注册关日志，这样日志文件句柄先关掉（Windows 上否则目录删不掉）
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(self._close_logging)

    @staticmethod
    def _close_logging():
        root = logging.getLogger()
        for h in list(root.handlers):
            root.removeHandler(h)
            h.close()

    def settings(self, **overrides):
        from pool5d_service.app.settings import Settings

        values = dict(
            _env_file=None,
            env="test",
            data_dir=self.root / "data", instance_dir=self.root / "instance", log_dir=self.root / "logs",
            models_dir=self.root / "models", pool_config="", log_level="ERROR",
            admin_username="admin", admin_password="test-password", jwt_secret="unit-test-secret",
            pipeline_enabled=False, mongo_uri="", mongo_env_file="", mongo_host="127.0.0.1", mongo_port=27017,
            mongo_username="", mongo_password="", mongo_uri_rewrite="", tushare_token="", tushare_env_file="",
        )
        values.update(overrides)
        s = Settings(**values)
        s.ensure_dirs()
        return s


def make_frame(insts: Sequence[str] = INSTS, seed: int = 0, n_extra: int = 0) -> pd.DataFrame:
    """一张假的全市场特征表：index = instrument，列 = 特征 + 明细。数值由 seed 决定，彼此不相关。"""
    names = list(insts) + [f"SZ9{i:05d}" for i in range(n_extra)]
    rng = np.random.default_rng(seed)
    cols = {}
    for c in FEAT_COLS:
        cols[c] = rng.normal(size=len(names))
    close = 10.0 + rng.uniform(0, 50, len(names))
    cols.update(close=close, open=close * 0.99,
                amount=rng.uniform(1e7, 9e9, len(names)), circ_mv=rng.uniform(2e9, 5e11, len(names)),
                pct_chg=rng.normal(0, 0.02, len(names)), ret3=rng.normal(0, 0.04, len(names)),
                amt20=rng.uniform(1e7, 9e9, len(names)))
    df = pd.DataFrame(cols, index=pd.Index(names, name="instrument"))
    df[BASE_COLS] = df[BASE_COLS].astype(np.float32)
    return df


def write_bundle(models_dir: Path, version: str, universe: str = "u2", topk: int = 3, cols: Sequence[str] = MODEL_COLS,
                 n_models: int = 1, window: int = 0, current: bool = True) -> Path:
    """写一个可以直接被 ModelManager 加载的模型包目录。"""
    d = models_dir / version
    d.mkdir(parents=True, exist_ok=True)
    files = []
    for k in range(n_models):
        rng = np.random.default_rng(100 + k)
        name = f"model_{k}.joblib"
        StubModel(rng.normal(size=len(cols)), seed=k).save(d / name)
        files.append(name)
    meta = {
        "name": "unit-test", "as_of": version, "pred_from": "2024-01-01", "train_start": "2023-01-01",
        "train_end": "2024-01-01", "window": window, "topk": topk, "cols": list(cols), "model_files": files,
        "created_at": "2024-05-10 18:00:00",
        "experiment": {"universe": universe, "feature_set": "f158x", "model": "xgb"},
    }
    (d / "bundle.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    if current:
        (models_dir / "CURRENT").write_text(version + "\n", encoding="utf-8")
    return d


def write_snapshot(data_dir: Path, day: str, frame: pd.DataFrame | None = None, pool=None, u2=None, seed: int = 0) -> pd.DataFrame:
    """写一天的快照（parquet + 名单 JSON）。默认取 INSTS 的前 6 只作为当日有行情的股票。"""
    frame = make_frame(seed=seed) if frame is None else frame
    (data_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    parquet = data_dir / "snapshots" / f"{day}.parquet"
    # 与流水线一样先写临时文件再替换：读的一方不会读到写了一半的文件
    frame.reset_index().to_parquet(parquet.with_name(parquet.name + ".tmp"))
    parquet.with_name(parquet.name + ".tmp").replace(parquet)
    names = list(frame.index)
    pool = names[1:5] if pool is None else pool
    u2 = names[0:4] if u2 is None else u2
    meta = {"date": day, "u2": list(u2), "u3": names, "pool": list(pool), "u2_size": len(u2), "pool_size": len(pool),
            "n_rows": len(frame), "feature_set": "f158x", "dataset": "test", "built_at": "2024-05-10 18:05:00"}
    (data_dir / "snapshots" / f"{day}.json").write_text(json.dumps(meta), encoding="utf-8")
    return frame


def write_state(data_dir: Path, calendar: Sequence[str], forward: Sequence[str] = (), ready_date: str | None = None,
                names: dict[str, str] | None = None):
    state = data_dir / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / "calendar.json").write_text(json.dumps({"calendar": list(calendar), "forward": list(forward), "source": "test"}),
                                         encoding="utf-8")
    (state / "names.json").write_text(json.dumps({"names": names or {i: f"股票{i[-6:]}" for i in INSTS}}), encoding="utf-8")
    (state / "state.json").write_text(json.dumps({"version": 1, "ready_date": ready_date or calendar[-1]}), encoding="utf-8")


def add_api_key(app, name: str = "tester", raw: str | None = None, rate_limit_per_min: int = 0, daily_quota: int = 0,
                expires_at=None, enabled: bool = True):
    """直接往库里插一个密钥。返回 (明文, KeyInfo, id)。

    与 ``create-key`` 命令行是同一条路径：只写库，不经后台接口，也不刷新服务里的密钥镜像——
    服务必须在查找时自己发现新密钥（见 KeyCache.lookup）。"""
    from pool5d_service.app.auth import generate_api_key, hash_key
    from pool5d_service.app.db_models import ApiKey

    plaintext, key_hash, prefix = generate_api_key() if raw is None else (raw, hash_key(raw), raw[:10])
    session = app.state.session_factory()
    try:
        row = ApiKey(key_hash=key_hash, key_prefix=prefix, name=name, enabled=enabled, rate_limit_per_min=rate_limit_per_min,
                     daily_quota=daily_quota, expires_at=expires_at)
        session.add(row)
        session.commit()
        key_id = row.id
    finally:
        session.close()
    return plaintext, app.state.key_cache.lookup(key_hash), key_id
