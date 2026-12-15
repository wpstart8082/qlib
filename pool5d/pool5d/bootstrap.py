"""qlib 初始化封装（训练、回测、每日推理共用）。

- provider 指向扩展数据集 qlib_ext（= 基础数据集镜像 + 扩展字段）；基础数据集保持只读。
- 关闭磁盘缓存（client 模式默认即关闭）：前复权价每天重算历史，落盘的缓存会过期，
  也避免 qlib 往数据目录里写 dataset_cache / features_cache。
- mlruns 指向 outputs/mlruns，所有实验记录集中存放。

qlib.init 在同一进程里可以重复调用（每次重新注册 provider），所以这里不做状态缓存。
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Optional

from .config import Paths, load_config, load_paths

_LAST_URI: dict = {}   # 本进程最近一次初始化用的数据目录，{"uri": str}


def quiet_qlib_warnings() -> None:
    """屏蔽两类无害的噪声告警（每个进程只设一次）：
    - pandas 在 numpy 2.x 上做 Timestamp - Timedelta 时的 timedelta 单位 DeprecationWarning；
    - qlib 对停牌股取价格时 np.nanmean 空切片的 RuntimeWarning。
    """
    if _LAST_URI.get("quiet"):
        return
    warnings.filterwarnings("ignore", message="The 'generic' unit for NumPy timedelta is deprecated", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning, module=r"^qlib\.utils\.index_data$")
    _LAST_URI["quiet"] = True


def init_qlib(
    paths: Optional[Paths] = None,
    provider_uri: Optional[Path | str] = None,
    kernels: Optional[int] = None,
    mlruns_dir: Optional[Path | str] = None,
    **overrides: Any,
) -> Paths:
    """初始化 qlib 并返回路径对象。

    Parameters
    ----------
    paths : 由 base.yaml 展开的目录；默认取配置。
    provider_uri : 覆盖数据目录（单测用合成数据集时传入）；默认 paths.ext_dir。
    kernels : 表达式计算的进程数；默认取 base.yaml 的 qlib.kernels。
    mlruns_dir : 覆盖 mlruns 目录；默认 paths.mlruns_dir。
    overrides : 其余原样透传给 qlib.init。

    不传 paths 与 provider_uri 时数据目录取配置里的默认值；如果本进程已经用别的目录初始化过
    （例如单测里的合成数据集），再这样调用会把数据源悄悄换掉，这里直接报错。
    显式传入 paths 或 provider_uri 是调用方自己选的目录，允许切换。
    """
    import qlib
    from qlib.constant import REG_CN

    default_uri = None
    if paths is None:
        paths = load_paths()
        default_uri = paths.ext_dir
    uri = Path(provider_uri) if provider_uri else paths.ext_dir
    if provider_uri is None and default_uri is not None and _LAST_URI and str(uri) != _LAST_URI["uri"]:
        raise RuntimeError(
            f"qlib 已用数据目录 {_LAST_URI['uri']} 初始化，不传 paths / provider_uri 会把数据源换成配置里的"
            f"默认目录 {uri}；要切换数据目录请显式传 provider_uri"
        )
    if not (uri / "calendars" / "day.txt").exists():
        raise FileNotFoundError(
            f"qlib 数据目录不完整：{uri}（缺 calendars/day.txt），请先执行 python -m pool5d data-ext build"
        )
    if kernels is None:
        kernels = int(load_config().get("qlib", {}).get("kernels", 8))
    mlruns = Path(mlruns_dir) if mlruns_dir else paths.mlruns_dir
    mlruns.mkdir(parents=True, exist_ok=True)

    kwargs: dict = dict(
        provider_uri=str(uri),
        region=REG_CN,
        dataset_cache=None,
        expression_cache=None,
        kernels=kernels,
        exp_manager={
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": f"file:{mlruns.as_posix()}", "default_exp_name": "pool5d"},
        },
    )
    kwargs.update(overrides)
    quiet_qlib_warnings()
    qlib.init(**kwargs)
    _LAST_URI.update(uri=str(uri), quiet=True)
    return paths
