"""模型封装：统一的 fit / predict / save / load 接口，滚动训练与每日推理只认这一层。

  LGBM / XGB / CatBoost   梯度提升树（缺失值由模型自己处理，不需要填充和标准化）
  Linear                  岭回归（按特征做 z-score、截断到 ±5、缺失填 0）
  MLP / ALSTM / GRU       PyTorch 模型（序列模型需要窗口数据，见 models_torch.py）

输入约定：X 是 float32 的 [样本数, 特征数] 矩阵（序列模型为 [样本数, 窗口, 特征数]），
y 是一维标签。fit 用 (X, y) 拟合，用 (X_valid, y_valid) 早停。
"""

from __future__ import annotations

import abc
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Sequence

import joblib
import numpy as np

from .dataset import is_binary_target


@contextmanager
def thread_limit(n_jobs: int):
    """fit / predict 期间限制 BLAS 与 torch 的线程数（多个实验并行时避免超额订阅）。"""
    n = max(1, int(n_jobs))
    torch = sys.modules.get("torch")
    prev = torch.get_num_threads() if torch is not None else None
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover
        threadpool_limits = None
    try:
        if threadpool_limits is not None:
            with threadpool_limits(limits=n):
                if torch is not None:
                    torch.set_num_threads(n)
                yield
        else:
            if torch is not None:
                torch.set_num_threads(n)
            yield
    finally:
        if torch is not None and prev is not None:
            torch.set_num_threads(prev)


class BaseModel(abc.ABC):
    """所有模型的基类。子类把参数放在 self.params，重写 _fit / _predict。"""

    default_window = 0        # 序列模型（输入是 [样本, 窗口, 特征]）覆盖成窗口长度

    def __init__(self, seed: int = 0, n_jobs: int = 4, **params):
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.params = dict(params)
        self.fitted = False
        self.info: dict = {}

    @property
    def name(self) -> str:
        return type(self).__name__

    # ---- 对外接口
    def fit(self, X: np.ndarray, y: np.ndarray, X_valid: Optional[np.ndarray] = None, y_valid: Optional[np.ndarray] = None,
            sample_weight: Optional[np.ndarray] = None) -> "BaseModel":
        with thread_limit(self.n_jobs):
            self.info = self._fit(X, y, X_valid, y_valid, sample_weight)
        self.fitted = True
        self.info.setdefault("n_train", int(len(y)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError(f"{self.name} 尚未训练")
        with thread_limit(self.n_jobs):
            return np.asarray(self._predict(X), dtype=np.float64).reshape(-1)

    def feature_importance(self) -> Optional[np.ndarray]:
        return None

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "BaseModel":
        """只加载本工具自己产出的模型文件（joblib 反序列化会执行 pickle，不要加载来源不明的文件）。"""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"{path} 不是 {cls.__name__}")
        return obj

    # ---- 子类实现
    @abc.abstractmethod
    def _fit(self, X, y, X_valid, y_valid, sample_weight) -> dict: ...

    @abc.abstractmethod
    def _predict(self, X) -> np.ndarray: ...


def warm_imports(classes: Sequence[str] = ()) -> None:
    """在主线程里把实验用到的库先导入一遍，再开工作线程。

    catboost 自己会导入 xgboost，torch / sklearn 之间也有共同的依赖：多个线程同时首次导入同一批模块时，
    Python 3.12 的跨线程导入死锁检测会把其中一路判成 "partially initialized module" 而报 ImportError。
    没装的库跳过（用到它的实验会在拟合时报 ImportError）。
    """
    for name in classes:
        model_class(name)
    for lib in ("lightgbm", "xgboost", "catboost"):
        try:
            __import__(lib)
        except ImportError:  # pragma: no cover - 没装可选依赖的环境
            pass


# ---------------------------------------------------------------- 树模型


class LGBM(BaseModel):
    """LightGBM。target 决定损失：rank/raw 用回归，sign/upN 用二分类。"""

    def __init__(self, seed=0, n_jobs=4, num_boost_round=1000, early_stopping_rounds=50, target="rank", **params):
        super().__init__(seed=seed, n_jobs=n_jobs, **params)
        self.num_boost_round = int(num_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.target = target
        self.model = None

    def _fit(self, X, y, X_valid, y_valid, sample_weight):
        import lightgbm as lgb

        binary = is_binary_target(self.target)
        metric = "binary_logloss" if binary else "l2"
        params = {
            "objective": "binary" if binary else "regression",
            "metric": metric,
            "verbosity": -1,
            "num_threads": self.n_jobs,
            "seed": self.seed,
            "force_col_wise": True,
        }
        params.update(self.params)
        train = lgb.Dataset(X, label=y, weight=sample_weight, free_raw_data=True)
        valid_sets, valid_names, callbacks = [], [], []
        has_valid = X_valid is not None and len(X_valid) > 0
        if has_valid:
            valid_sets.append(lgb.Dataset(X_valid, label=y_valid, reference=train))
            valid_names.append("valid")
            if self.early_stopping_rounds:
                callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))
        self.model = lgb.train(params, train, num_boost_round=self.num_boost_round, valid_sets=valid_sets,
                               valid_names=valid_names, callbacks=callbacks)
        info = {"best_iter": int(self.model.best_iteration or 0)}
        if has_valid:
            # 实验参数可以覆盖 objective / metric（如分位数回归），所以取早停实际监控的那一项
            info["valid_loss"] = float(next(iter(self.model.best_score["valid"].values())))
        return info

    def _predict(self, X):
        return self.model.predict(X, num_iteration=self.model.best_iteration or None)

    def feature_importance(self) -> np.ndarray:
        return np.asarray(self.model.feature_importance(importance_type="gain"), dtype=np.float64)


class XGB(BaseModel):
    """XGBoost（hist 法）。"""

    def __init__(self, seed=0, n_jobs=4, num_boost_round=1000, early_stopping_rounds=50, target="rank", **params):
        super().__init__(seed=seed, n_jobs=n_jobs, **params)
        self.num_boost_round = int(num_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.target = target
        self.model = None

    def _fit(self, X, y, X_valid, y_valid, sample_weight):
        import xgboost as xgb

        binary = is_binary_target(self.target)
        params = {
            "objective": "binary:logistic" if binary else "reg:squarederror",
            "eval_metric": "logloss" if binary else "rmse",
            "tree_method": "hist",
            "nthread": self.n_jobs,
            "seed": self.seed,
        }
        params.update(self.params)
        dtrain = xgb.DMatrix(X, label=y, weight=sample_weight)
        evals = [(xgb.DMatrix(X_valid, label=y_valid), "valid")] if X_valid is not None and len(X_valid) > 0 else []
        self.model = xgb.train(params, dtrain, num_boost_round=self.num_boost_round, evals=evals, verbose_eval=False,
                               early_stopping_rounds=self.early_stopping_rounds if evals else None)
        best = self.model.best_iteration
        return {"best_iter": int(best + 1) if best is not None else int(self.model.num_boosted_rounds())}

    def _predict(self, X):
        import xgboost as xgb

        # iteration_range 的终点填 0 表示用到 best_iteration 为止（早停后模型里还有多训练的若干轮，不能全用）
        return self.model.predict(xgb.DMatrix(X), iteration_range=(0, 0))

    def feature_importance(self) -> np.ndarray:
        score = self.model.get_score(importance_type="gain")
        return np.array([score.get(f"f{i}", 0.0) for i in range(self.model.num_features())], dtype=np.float64)


class CatBoost(BaseModel):
    """CatBoost（CPU）。"""

    def __init__(self, seed=0, n_jobs=4, num_boost_round=1000, early_stopping_rounds=50, target="rank", **params):
        super().__init__(seed=seed, n_jobs=n_jobs, **params)
        self.num_boost_round = int(num_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.target = target
        self.model = None

    def _fit(self, X, y, X_valid, y_valid, sample_weight):
        from catboost import CatBoostClassifier, CatBoostRegressor

        kw = dict(iterations=self.num_boost_round, od_type="Iter", od_wait=self.early_stopping_rounds,
                  random_seed=self.seed, thread_count=self.n_jobs, verbose=False, allow_writing_files=False)
        kw.update(self.params)
        cls = CatBoostClassifier if is_binary_target(self.target) else CatBoostRegressor
        self.model = cls(**kw)
        has_valid = X_valid is not None and len(X_valid) > 0
        eval_set = (X_valid, y_valid) if has_valid else None
        self.model.fit(X, y, sample_weight=sample_weight, eval_set=eval_set, use_best_model=has_valid)
        it = self.model.get_best_iteration()
        return {"best_iter": int(it + 1 if it is not None else self.num_boost_round)}

    def _predict(self, X):
        if is_binary_target(self.target):
            return self.model.predict_proba(X)[:, 1]
        return self.model.predict(X)

    def feature_importance(self) -> np.ndarray:
        return np.asarray(self.model.get_feature_importance(), dtype=np.float64)


# ---------------------------------------------------------------- 线性模型


class Linear(BaseModel):
    """岭回归：特征按训练集做 z-score 并截断到 ±clip，缺失填 0；闭式解 (XᵀX + λ·n·I)β = Xᵀy。"""

    def __init__(self, seed=0, n_jobs=4, alpha=1.0, clip: float = 5.0, **params):
        super().__init__(seed=seed, n_jobs=n_jobs, **params)
        self.alpha = float(alpha)
        self.clip = float(clip)
        self.mean = self.std = self.beta = None

    def _standardize(self, X, fit=False):
        X64 = X.astype(np.float64)
        if fit:
            finite = np.isfinite(X64)
            cnt = finite.sum(axis=0)
            self.mean = np.where(cnt > 0, np.where(finite, X64, 0.0).sum(axis=0) / np.maximum(cnt, 1), 0.0)
            diff = np.where(finite, X64 - self.mean, 0.0)
            std = np.sqrt((diff ** 2).sum(axis=0) / np.maximum(cnt - 1, 1))
            self.std = np.where((cnt > 1) & (std > 1e-12), std, 1.0)
        Z = (X64 - self.mean) / self.std
        return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -self.clip, self.clip)

    def _fit(self, X, y, X_valid, y_valid, sample_weight):
        Z = self._standardize(X, fit=True)
        t = y.astype(np.float64)
        if sample_weight is None:
            A, b, n = Z.T @ Z, Z.T @ t, float(len(t))
        else:
            w = sample_weight.astype(np.float64)
            Zw = Z * w[:, None]
            A, b, n = Z.T @ Zw, Zw.T @ t, float(w.sum())
        A[np.diag_indices_from(A)] += self.alpha * n
        self.beta = np.linalg.solve(A, b)
        info = {}
        if X_valid is not None and len(X_valid):
            p = self._standardize(X_valid) @ self.beta
            info["valid_loss"] = float(np.mean((p - y_valid) ** 2))
        return info

    def _predict(self, X):
        return self._standardize(X) @ self.beta

    def feature_importance(self) -> np.ndarray:
        return np.abs(self.beta)


# ---------------------------------------------------------------- 注册表

REGISTRY = {"lgbm": LGBM, "xgb": XGB, "catboost": CatBoost, "linear": Linear}


def register(name: str, cls) -> None:
    REGISTRY[name] = cls


def model_class(name: str):
    """按名字取模型类；深度模型在 models_torch 里，用到时才导入（导入它就要加载 torch）。"""
    key = name.lower()
    if key not in REGISTRY:
        from . import models_torch  # noqa: F401 - 导入即注册 mlp / alstm / gru
    return REGISTRY[key]


def model_window(spec: dict) -> int:
    """模型需要的窗口长度（序列模型 >0，其余 0）。"""
    return int(spec.get("window") or model_class(spec["class"]).default_window)


def make_model(spec: dict, seed: int, n_jobs: int) -> BaseModel:
    """spec = {"class": "lgbm", "params": {...}, ...}；params 以外的键直接传给构造函数。"""
    spec = {k: v for k, v in dict(spec).items() if k != "window"}
    cls = model_class(spec.pop("class"))
    params = spec.pop("params", None)
    model = cls(seed=seed, n_jobs=n_jobs, **spec)
    if params:
        model.params.update(params)
    return model
