# pool5d 评分服务（pool5d_service）

把 pool5d 生产模型封装成常驻服务：每个交易日收盘后自动更新行情、重建股票池、给全市场预算特征；TradingAgents-CN 传入一批股票代码，服务返回它们"未来 5 日相对强弱"的排名。

完整的部署、接口、定时任务、后台与排错说明见 [`../docs/05_评分服务部署与接口.md`](../docs/05_评分服务部署与接口.md)。

## 组成

一个容器 `pool5d-api`（端口 8010）：

- **API 进程**：FastAPI。加载模型包、读特征快照、打分、后台页面。不导入 qlib，启动只要几秒。
- **调度器**：每个交易日 17:00 触发流水线，之后对账，数据没到位就重试（默认每 10 分钟一次，到 23:30）。
- **流水线子进程**：`python -m pool5d_service.pipeline sync`。拉 Tushare 行情 → 重建 qlib 数据集 → 建池 → 生成特征快照。Mongo 只读（交易日历、指数行情、股票基础信息、收盘价对账）。

模型包从宿主机 `pool5d/outputs/production` 只读挂载到 `/models`；重训仍在宿主机上做（`python -m pool5d retrain`），改 `CURRENT` 后服务自动热加载。

## 快速开始

```
cd pool5d/pool5d_service
cp .env.example .env                       # 填 POOL5D_ADMIN_PASSWORD、POOL5D_MONGO_URI、POOL5D_TUSHARE_TOKEN
docker compose up -d --build               # 国内网络全量构建约 4 分钟，只改代码约 1 分钟
docker compose logs -f pool5d-api          # 数据卷是空的时候自动初始化，实测约 12 分钟
docker compose exec pool5d-api python -m pool5d_service create-key --name tradingagents-cn
```

之后在容器网络内调用（TradingAgents-CN 的后端）：

```
POST http://pool5d-api:8010/v1/score
X-API-Key: p5d-...
Content-Type: application/json

{"instruments": ["600519.SH", "000858", "SZ300750"], "on_stale": "wait", "wait_seconds": 60}
```

后台：`http://127.0.0.1:8010/admin`；接口文档：`http://127.0.0.1:8010/api/docs`。

## 目录

| 位置 | 内容 |
|---|---|
| `app/` | API 进程：配置、SQLite、鉴权、模型加载、评分、快照、接口、后台接口、调度、流水线子进程管理 |
| `pipeline/` | 数据流水线：Tushare 原始层、Mongo 读取、数据集构建、扩展字段、建池、特征快照、编排 |
| `static/` | 后台单页（`admin/`）与 Swagger 资源（`vendor/`） |
| `tests/` | 单元测试 |
| `Dockerfile`、`Dockerfile.dockerignore`、`docker-compose.yml`、`.env.example` | 构建与部署 |

## 测试

```
cd pool5d
../.venv/Scripts/python.exe -m unittest discover -s pool5d_service/tests -t .
```

263 项，不访问网络、不监听端口，约 45 秒。

## 不在容器里做的事

- **重训模型**：在宿主机上做（`python -m pool5d retrain`），需要完整的历史数据和较长的计算时间；容器里的行情窗口只有 365 天，只够推理。
- **写 Mongo**：服务对 Mongo 只读。
