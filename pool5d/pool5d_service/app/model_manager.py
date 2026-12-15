"""模型包管理：加载 /models 下的生产模型包，跟随 CURRENT 自动切换，后台也可以固定某一版。

模型目录是只读挂载的宿主机 pool5d/outputs/production；重训、回滚都在宿主机上改 CURRENT，
这里只负责每隔一段时间看一眼 CURRENT，变了就加载新包、校验通过后原子替换。
加载逻辑与 pool5d.retrain.load_bundle 相同，但不导入 retrain（它会在模块级拉起一大串训练依赖）。
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from pool5d.models import BaseModel

from .scoring import DOMAINS

log = logging.getLogger("pool5d_service.model_manager")
CURRENT_FILE = "CURRENT"


def _read_current(models_dir: Path) -> str:
    f = models_dir / CURRENT_FILE
    return f.read_text(encoding="utf-8").strip() if f.exists() else ""


def load_bundle(models_dir: Path, version: str) -> dict:
    """读一个模型包并加载其中的模型；包不完整或服务不支持时抛 ValueError。"""
    bundle_dir = models_dir / version
    f = bundle_dir / "bundle.json"
    if not bundle_dir.is_dir() or not f.exists():
        raise ValueError(f"模型包不存在或缺少 bundle.json：{version}")
    bundle = json.loads(f.read_text(encoding="utf-8"))
    cols = bundle.get("cols")
    if not isinstance(cols, list) or not cols:
        raise ValueError("模型包的 cols 为空")
    if int(bundle.get("window", 0) or 0) != 0:
        raise ValueError(f"服务只支持非序列模型包（window=0），这个包的 window={bundle.get('window')}")
    if bundle.get("experiment", {}).get("universe", "u1") not in DOMAINS:
        raise ValueError(f"模型包的训练域不受支持：{bundle.get('experiment', {}).get('universe')!r}")
    files = bundle.get("model_files") or []
    if not files:
        raise ValueError("模型包没有 model_files")
    bundle["_dir"] = str(bundle_dir)
    bundle["_models"] = [BaseModel.load(bundle_dir / name) for name in files]
    bundle["version"] = version
    return bundle


def bundle_summary(bundle: dict, loaded: bool = False) -> dict:
    exp = bundle.get("experiment", {})
    return {
        "version": bundle.get("version") or bundle.get("as_of"), "name": bundle.get("name"),
        "as_of": bundle.get("as_of"), "pred_from": bundle.get("pred_from"), "train_start": bundle.get("train_start"),
        "train_end": bundle.get("train_end"), "universe": exp.get("universe"), "feature_set": exp.get("feature_set"),
        "model": exp.get("model"), "n_models": len(bundle.get("model_files") or []), "topk": bundle.get("topk"),
        "n_features": len(bundle.get("cols") or []), "created_at": bundle.get("created_at"), "loaded": loaded,
    }


class ModelManager:
    def __init__(self, models_dir: Path, poll_seconds: int = 30):
        self.models_dir = Path(models_dir)
        self.poll_seconds = max(5, int(poll_seconds))
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._active: dict | None = None
        self._pin = ""                       # 非空 = 固定用这一版，不再跟随 CURRENT
        self._last_check = 0.0
        self._last_error = ""
        self._events: list[dict] = []        # 最近的加载 / 切换记录

    # ------------------------------------------------------------------ 查询
    def current_version(self) -> str:
        try:
            return _read_current(self.models_dir)
        except OSError:
            return ""

    def versions(self) -> list[dict]:
        """模型目录下所有完整的版本（只读 bundle.json，不加载模型）。"""
        out = []
        active = self.active()
        cur = self.current_version()
        try:
            dirs = sorted((d for d in self.models_dir.iterdir() if d.is_dir() and (d / "bundle.json").exists()),
                          reverse=True)
        except OSError:
            dirs = []
        for d in dirs:
            try:
                b = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out.append({**bundle_summary(b), "version": d.name, "is_current": d.name == cur,
                        "loaded": bool(active and active["version"] == d.name), "pinned": d.name == self._pin})
        return out

    def active(self) -> dict | None:
        with self._lock:
            return self._active

    @property
    def pin(self) -> str:
        """非空 = 固定用这一版；空串 = 跟随 CURRENT。"""
        with self._lock:
            return self._pin

    def status(self) -> dict:
        with self._lock:
            active, pin, err, events = self._active, self._pin, self._last_error, list(self._events)
        return {
            "current": self.current_version(), "pin": pin, "follow_current": not pin,
            "active": bundle_summary(active, True) if active else None,
            "loaded_at": active.get("_loaded_at") if active else None,
            "error": err, "events": events[-20:], "models_dir": str(self.models_dir),
        }

    # ------------------------------------------------------------------ 加载
    def _record(self, kind: str, version: str, detail: str = "") -> None:
        with self._lock:
            self._events.append({"at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "kind": kind,
                                 "version": version, "detail": detail})
            del self._events[:-50]

    def load(self, version: str) -> dict:
        """加载指定版本并设为当前（加载失败时保留原来的，抛 ValueError）。"""
        with self._load_lock:
            cur = self.active()
            if cur is not None and cur["version"] == version:
                return cur
            t0 = time.time()
            try:
                new = load_bundle(self.models_dir, version)
            except Exception as e:  # noqa: BLE001 - 任何加载失败都不能让已加载的模型受影响
                with self._lock:
                    self._last_error = f"加载模型包 {version} 失败：{e}"
                self._record("error", version, str(e))
                log.exception("加载模型包 %s 失败", version)
                raise ValueError(str(e)) from e
            new["_loaded_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with self._lock:
                self._active = new
                self._last_error = ""
            self._record("load", version, f"{len(new['_models'])} 个模型，{time.time() - t0:.1f}s")
            log.info("模型包已加载：%s（训练到 %s，%s × %s）", version, new.get("train_end"),
                     new["experiment"].get("universe"), new["experiment"].get("feature_set"))
            return new

    def check(self, force: bool = False) -> str | None:
        """看一眼该用哪一版（固定版优先，否则 CURRENT），与当前已加载的不同就加载。返回变化说明。"""
        if time.monotonic() - self._last_check < self.poll_seconds and not force:
            return None
        self._last_check = time.monotonic()
        with self._lock:
            pin = self._pin
        want = pin or self.current_version()
        if not want:
            with self._lock:
                self._last_error = "模型目录里没有 CURRENT（还没有重训出生产模型）"
            return None
        cur = self.active()
        if cur is not None and cur["version"] == want:
            return None
        try:
            self.load(want)
        except ValueError:
            return None      # 失败原因已记在 last_error / events 里，继续用旧模型
        return f"{cur['version'] if cur else '无'} -> {want}"

    def set_pin(self, version: str) -> None:
        """固定到某一版（空串 = 跟随 CURRENT）。版本不存在时抛 ValueError。"""
        version = (version or "").strip()
        if version and not (self.models_dir / version / "bundle.json").exists():
            raise ValueError(f"模型目录下没有版本 {version}")
        with self._lock:
            self._pin = version
        self._record("pin" if version else "unpin", version or self.current_version())
        self.check(force=True)
