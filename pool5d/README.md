# pool5d

在"每日股票池"内训练 5 日收益排序模型：每个交易日收盘后对池内股票打分，给出未来 5 个交易日相对更好的标的。基于 Qlib 的数据与回测组件，训练、评估、每日推理都在这个目录里。

- **股票池**（`configs/pool_definition.yaml`，建池、回测、每日推理共用一份定义）：收盘价站上 60 日均线；3% < 当日涨幅 < 9%；0% < 5 日累计涨幅 < 12%；0.5% < 3 日累计涨幅 < 12%；20 日日均成交额 > 2 亿元；流通市值 > 30 亿元；非 ST。
- **标签**：T+1 开盘买入、持有 5 个交易日、T+6 开盘卖出的收益。
- **训练方式**：每 63 个交易日滚动重训；超参只在 2020 ~ 2022 上搜索，2023 ~ 2024 年中只用于复核，2024-07 之后是只评估一次的留出测试期。
- **交付**：代码与命令行工具、实验台账、生产模型与重训工具、评分服务（`pool5d_service/`，独立 Docker 镜像）、五份文档（`docs/`）。

**结果一句话**：模型对"池内哪几只未来 5 日相对更好"有稳定区分力（V1 / V2 / 留出测试期 Rank IC 0.116 / 0.187 / 0.135，14/14 个半年度跑赢等权股票池），但这个股票池在"T+1 开盘买入、持有 5 日"的口径下 2023 ~ 2024-06 平均收益为负，所以验证期组合绝对收益为负（V1 −5.2%、V2 −12.7%，持仓 5 只）；留出测试期（2024-07 ~ 2026-12-10，从未参与任何调参）池子漂移接近零，同一模型年化 +12.1%、最大回撤 −35%。详见 `docs/03_模型回测报告.md`。

最终配置：XGBoost（U2 训练域 × F158X 特征 × 秩分位目标，3 种子集成，每 63 个交易日重训），上线持仓 5 只，见 `configs/production.yaml`。

## 快速开始

所有命令在 `E:\AIProject\Qlib\pool5d\` 下用项目的虚拟环境执行（下文简写为 `python`）：

```
cd E:\AIProject\Qlib\pool5d
E:\AIProject\Qlib\.venv\Scripts\python.exe -m pool5d <子命令>
```

**每日打分**（收盘后、Tushare 当日数据到位之后，建议 17:30 以后）：

```
python -m pool5d data-ext sync      # 同步基础数据集的改动，补采新增交易日的流通市值 / ST / 涨跌停价
python -m pool5d pool               # 重建股票池（约 2 分钟）
python -m pool5d predict            # 给日历最后一个交易日的股票池打分 -> outputs/scores/score_YYYYMMDD.csv
```

`predict --date 2026-12-10` 指定日期，`predict --pool-file 清单.csv` 用你自己的股票池。

**评分服务**（常驻 Docker 容器，给 TradingAgents-CN 提供打分接口；自动更新行情、定时运行、带后台管理）：

```
cd pool5d_service
cp .env.example .env                       # 填后台密码、Mongo 连接串、Tushare token
docker compose up -d --build
docker compose exec pool5d-api python -m pool5d_service create-key --name tradingagents-cn
```

接口与部署详见 `docs/05_评分服务部署与接口.md`。容器内的流水线与命令行 `predict` 走的是同一组打分函数，分数逐位相等。

**重训模型**（节奏见 `docs/04_每日推理与运维手册.md` 第 3 节）：

```
python -m pool5d data-ext sync
python -m pool5d pool
python -m pool5d features build --start 2026-01-01      # 把特征仓库补到最新交易日（跨年后改成本年 1 月 1 日）
python -m pool5d retrain                                  # 按 configs/production.yaml 训练，产物在 outputs/production/
```

## 目录

```
configs/
  base.yaml                 路径、时间切分、回测口径
  pool_definition.yaml      股票池条件（唯一定义）
  production.yaml           线上模型的配置
  experiments/*.yaml        各轮实验的配置
pool5d/                     Python 包（python -m pool5d <子命令>）
pool5d_service/             评分服务：FastAPI 接口 + 数据流水线 + 后台页面，独立 Docker 镜像（说明见其 README.md）
docs/                       01 数据与股票池 · 02 实验设计与调参记录 · 03 模型回测报告 · 04 每日推理与运维手册 · 05 评分服务部署与接口
tests/                      单元测试
outputs/                    实验台账、各实验的样本外分数、基准、超参搜索结果、报告、生产模型、每日打分（不进版本库）
```

扩展数据集、特征仓库、股票池标记在 `E:\AIProject\Qlib\data\pool5d\`；基础数据集 `qlib_cn_qfq_tsofficial_20261210` 全程只读。

## 常用命令

| 命令 | 用途 |
|---|---|
| `python -m pool5d validate` | 数据与特征校验（8 项） |
| `python -m pool5d baseline --periods V1,V2` | 计算并落盘基准：等权股票池、池内随机选股 |
| `python -m pool5d run configs/experiments/<文件>.yaml --periods V1,V2` | 跑实验，写台账与分数 |
| `python -m pool5d search --family lgbm --trials 40 --universe u2 --day-step 3` | 超参搜索（只用 V1） |
| `python -m pool5d report ledger` | 台账导出为 `outputs/ledger/experiments.md` |
| `python -m pool5d report model --names <实验名> --periods V1,V2` | 回测报告：约束判定、持仓数 × 成本、分年分半年、净值图 |
| `python -m unittest discover -s tests -t .` | 单元测试（评分服务的测试：`python -m unittest discover -s pool5d_service/tests -t .`） |

留出测试期（2024-07 ~ 2026-12）受保护：`run`、`baseline`、`report` 必须显式加 `--include-test` 才会评估它。各子命令的参数见 `python -m pool5d <子命令> --help`。

## 文档

| 文档 | 内容 |
|---|---|
| [`docs/01_数据与股票池.md`](docs/01_数据与股票池.md) | 数据来源、扩展字段与覆盖率、股票池口径与体检结果、训练域、已知局限 |
| [`docs/02_实验设计与调参记录.md`](docs/02_实验设计与调参记录.md) | 评价协议、对照基准、各轮对比表、诊断、决策日志 |
| [`docs/03_模型回测报告.md`](docs/03_模型回测报告.md) | 最终模型在验证期与留出测试期的表现、风险与局限 |
| [`docs/04_每日推理与运维手册.md`](docs/04_每日推理与运维手册.md) | 每日打分、数据同步、模型重训、故障排查 |
| [`docs/05_评分服务部署与接口.md`](docs/05_评分服务部署与接口.md) | 评分服务：部署、接口与调用约定、定时任务、后台、验证记录 |

## 环境

Python 3.12.10、pyqlib 0.9.9.dev0、lightgbm 4.7.0、xgboost 3.4.1、numpy 2.5.5、pandas 2.3.3、torch 2.15.0（CPU 版，仅序列模型用到）。可选项：catboost 1.2.10、optuna 5.1.0。扩展数据用 Tushare（`daily_basic`、`stk_limit`、`stock_st` 三个接口）。
