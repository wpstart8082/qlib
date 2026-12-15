# syntax=docker/dockerfile:1
# pool5d 评分服务镜像：API 进程 + 数据流水线子进程，都跑在这一个容器里。
#
# 构建上下文必须是仓库根目录（要把 qlib 源码带进来编译），哪些文件会进上下文见 Dockerfile.dockerignore：
#   cd <仓库根目录>
#   docker build -f pool5d/pool5d_service/Dockerfile -t pool5d-scoring-service:latest .
# 或者在 pool5d/pool5d_service 下 `docker compose build`。
#
# 国内网络构建慢时指定镜像源（腾讯云源实测全量约 4 分钟；用 compose 构建时在 .env 里设
# POOL5D_PIP_INDEX_URL、POOL5D_DEBIAN_MIRROR，.env.example 里已填好同样的值）：
#   docker build -f pool5d/pool5d_service/Dockerfile \
#       --build-arg PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple \
#       --build-arg DEBIAN_MIRROR=https://mirrors.cloud.tencent.com/debian .
# DEBIAN_MIRROR 只替换 apt 源地址的主机部分，debian-security 会跟着变成 <DEBIAN_MIRROR>-security。
ARG PYTHON_VERSION=3.12

# ============================================================================ 构建阶段：编译 pyqlib，装好虚拟环境
FROM python:${PYTHON_VERSION}-slim AS build
ARG PIP_INDEX_URL=""
ARG DEBIAN_MIRROR=""

# g++：编译 qlib.data._libs.rolling / expanding 两个 Cython 扩展
RUN if [ -n "$DEBIAN_MIRROR" ]; then \
        for f in /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list; do \
            if [ -f "$f" ]; then sed -i "s|http://deb.debian.org/debian|$DEBIAN_MIRROR|g" "$f"; fi; \
        done; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # 仓库源码不带 .git 进构建上下文，setuptools-scm 取不到版本，显式告诉它（与宿主机安装的版本一致）
    SETUPTOOLS_SCM_PRETEND_VERSION=0.9.9.dev0

WORKDIR /src
COPY pool5d/pool5d_service/requirements.txt pool5d/pool5d_service/requirements-build.txt \
     pool5d/pool5d_service/constraints.txt /src/reqs/

# 先装编译工具链（setuptools / Cython / numpy），再用它编译 qlib
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install ${PIP_INDEX_URL:+-i ${PIP_INDEX_URL}} -c /src/reqs/constraints.txt \
        -r /src/reqs/requirements-build.txt

# 只带 pyqlib 构建需要的文件；qlib/ 里的 .pyd / .cpp 是宿主机构建留下的中间产物，dockerignore 已排除
COPY setup.py pyproject.toml README.md MANIFEST.in LICENSE /src/qlib-src/
COPY qlib/ /src/qlib-src/qlib/

# --no-build-isolation：用上面装好的 setuptools / Cython / numpy 编译（不用 pip 临时拉一套新的）
RUN /opt/venv/bin/pip install ${PIP_INDEX_URL:+-i ${PIP_INDEX_URL}} -c /src/reqs/constraints.txt \
        --no-build-isolation /src/qlib-src \
    # 服务自身的依赖；闭包里其余包的版本由 constraints.txt 锁死
    && /opt/venv/bin/pip install ${PIP_INDEX_URL:+-i ${PIP_INDEX_URL}} -c /src/reqs/constraints.txt \
        -r /src/reqs/requirements.txt \
    && /opt/venv/bin/pip check

# ============================================================================ 运行阶段：只带虚拟环境和业务代码
FROM python:${PYTHON_VERSION}-slim
ARG DEBIAN_MIRROR=""

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TZ=Asia/Shanghai \
    PATH="/opt/venv/bin:$PATH" \
    # pool5d 包在 /app/pool5d/pool5d，服务在 /app/pool5d/pool5d_service
    PYTHONPATH=/app/pool5d:/app \
    # 所有可变状态都在 /data 这一个卷里：行情窗口、数据集、特征快照、SQLite、日志
    POOL5D_DATA_DIR=/data \
    POOL5D_INSTANCE_DIR=/data/db \
    POOL5D_LOG_DIR=/data/logs \
    POOL5D_MODELS_DIR=/models \
    JOBLIB_TEMP_FOLDER=/data/tmp

# libgomp1：lightgbm / xgboost 的 OpenMP 运行库（slim 基础镜像不带）
RUN if [ -n "$DEBIAN_MIRROR" ]; then \
        for f in /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list; do \
            if [ -f "$f" ]; then sed -i "s|http://deb.debian.org/debian|$DEBIAN_MIRROR|g" "$f"; fi; \
        done; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 非 root 运行。/data 现在就建好并交给 appuser：Docker 第一次创建命名卷时会沿用这里的属主，
# 否则新卷属于 root，容器里写不进去。
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data \
    && chown appuser:appuser /data

COPY --from=build /opt/venv /opt/venv
COPY --chown=appuser pool5d/pool5d /app/pool5d/pool5d
COPY --chown=appuser pool5d/configs /app/pool5d/configs
COPY --chown=appuser pool5d/pool5d_service /app/pool5d/pool5d_service

# 冒烟：API 进程要用的东西都能导入，而且不会把 qlib / torch / mlflow 带进来
RUN python -c "import pool5d_service.app.main, pool5d_service.app.admin_api, pool5d_service.app.score_api, sys;\
assert not any(m in sys.modules for m in ('qlib', 'torch', 'mlflow')), 'API 进程不应导入 qlib/torch/mlflow'" \
    && python -c "import qlib.data._libs.rolling, qlib.data._libs.expanding, xgboost, pandas, numpy;\
print('qlib', qlib.__version__, '| xgboost', xgboost.__version__, '| pandas', pandas.__version__, '| numpy', numpy.__version__)"

USER appuser
WORKDIR /app/pool5d

EXPOSE 8010
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/healthz', timeout=4)"]

CMD ["python", "-m", "pool5d_service", "serve"]
