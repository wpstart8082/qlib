/* pool5d 评分服务管理后台 SPA（Vue3 + Element Plus + ECharts，CDN 全局构建，零构建工具链） */
/* global Vue, ElementPlus, ElementPlusIconsVue, echarts */

const { createApp, ref, reactive, computed, onMounted, onBeforeUnmount, nextTick } = Vue;

const TOKEN_KEY = "pool5d_admin_token";
const auth = reactive({ token: localStorage.getItem(TOKEN_KEY) || "" });

// ---------------------------------------------------------------- API helper
async function api(method, url, body) {
  const headers = { "Content-Type": "application/json" };
  if (auth.token) headers["Authorization"] = "Bearer " + auth.token;
  const resp = await fetch(url, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (resp.status === 401 && !url.endsWith("/login")) {
    localStorage.removeItem(TOKEN_KEY);
    auth.token = "";
    throw Object.assign(new Error("登录已过期，请重新登录"), { fatal401: true });
  }
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail = data.detail;
    const msg =
      typeof detail === "string"
        ? detail
        : detail && detail.message
          ? detail.message
          : JSON.stringify(detail || {});
    throw Object.assign(new Error(msg || `HTTP ${resp.status}`), { status: resp.status, data });
  }
  return data;
}

function toast(e) {
  if (e && e.fatal401) return;
  ElementPlus.ElMessage.error((e && e.message) || String(e));
}

function fmtTs(v) {
  if (!v) return "-";
  if (/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(v)) return v; // 服务端给的是北京时间字符串，原样显示
  const d = new Date(v);
  if (isNaN(d.getTime())) return String(v);
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}
function fmtUptime(s) {
  if (s == null) return "-";
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h > 0 ? `${h}小时${m}分` : `${m}分${s % 60}秒`;
}
function num(v, d = 4) {
  return v === null || v === undefined ? "-" : Number(v).toFixed(d);
}
function pct(v, d = 2) {
  return v === null || v === undefined ? "-" : (Number(v) * 100).toFixed(d) + "%";
}
const STATUS_TYPE = {
  succeeded: "success", skipped: "info", failed: "danger", timeout: "danger", not_ready: "warning",
  busy: "warning", running: "primary", queued: "warning", error: "danger",
};
function statusType(s) {
  return STATUS_TYPE[s] || "info";
}
const STATUS_TEXT = {
  succeeded: "成功", skipped: "无需重建", failed: "失败", timeout: "超时终止", not_ready: "数据未就绪",
  busy: "已有任务在跑", running: "运行中", queued: "排队中",
};
function statusText(s) {
  return STATUS_TEXT[s] || s || "-";
}

// ---------------------------------------------------------------- Login
const LoginView = {
  emits: ["logged-in"],
  setup(props, { emit }) {
    const form = reactive({ username: "", password: "" });
    const loading = ref(false);
    const doLogin = async () => {
      loading.value = true;
      try {
        const r = await api("POST", "/api/admin/login", { ...form });
        localStorage.setItem(TOKEN_KEY, r.token);
        auth.token = r.token;
        emit("logged-in", r);
      } catch (e) {
        ElementPlus.ElMessage.error(e.message);
      } finally {
        loading.value = false;
      }
    };
    return { form, loading, doLogin };
  },
  template: `
  <div class="login-wrap">
    <div class="login-card">
      <div class="login-title">📊 pool5d 评分服务</div>
      <div class="login-sub">管理控制台 · pool5d Scoring Service Console</div>
      <el-form :model="form" @submit.prevent="doLogin">
        <el-form-item>
          <el-input v-model="form.username" placeholder="管理员账号" size="large" autofocus>
            <template #prefix><el-icon><User /></el-icon></template>
          </el-input>
        </el-form-item>
        <el-form-item>
          <el-input v-model="form.password" type="password" placeholder="密码" size="large" show-password @keyup.enter="doLogin">
            <template #prefix><el-icon><Lock /></el-icon></template>
          </el-input>
        </el-form-item>
        <el-button type="primary" size="large" style="width:100%" :loading="loading" @click="doLogin">登 录</el-button>
      </el-form>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- 仪表盘
const Dashboard = {
  setup() {
    const ov = ref(null);
    const callsChartEl = ref(null);
    const force = ref(false);
    const starting = ref(false);
    let callsChart = null, timer = null;

    const renderCharts = async () => {
      await nextTick();
      if (!ov.value || !callsChartEl.value) return;
      if (!callsChart) callsChart = echarts.init(callsChartEl.value);
      const hours = ov.value.hourly_series.map((x) => x.hour);
      callsChart.setOption({
        tooltip: { trigger: "axis" },
        legend: { data: ["成功", "失败", "平均耗时(ms)"], top: 0 },
        grid: { left: 50, right: 55, top: 36, bottom: 30 },
        xAxis: { type: "category", data: hours, axisLabel: { fontSize: 10 } },
        yAxis: [
          { type: "value", name: "调用次数", minInterval: 1 },
          { type: "value", name: "ms", splitLine: { show: false } },
        ],
        series: [
          { name: "成功", type: "bar", stack: "calls", barMaxWidth: 26, itemStyle: { color: "#409eff" }, data: ov.value.hourly_series.map((x) => x.ok) },
          { name: "失败", type: "bar", stack: "calls", barMaxWidth: 26, itemStyle: { color: "#f56c6c" }, data: ov.value.hourly_series.map((x) => x.error) },
          { name: "平均耗时(ms)", type: "line", yAxisIndex: 1, smooth: true, itemStyle: { color: "#e6a23c" }, data: ov.value.hourly_series.map((x) => x.latency_avg_ms) },
        ],
      });
    };
    const refresh = async () => {
      try {
        ov.value = await api("GET", "/api/admin/overview");
        await renderCharts();
      } catch (e) {
        toast(e);
      }
    };
    const runNow = async () => {
      starting.value = true;
      try {
        await api("POST", "/api/admin/pipeline/run", { force: force.value });
        ElementPlus.ElMessage.success("流水线已启动，稍后刷新状态");
        await refresh();
      } catch (e) {
        toast(e);
      } finally {
        starting.value = false;
      }
    };
    const onResize = () => callsChart && callsChart.resize();

    onMounted(async () => {
      await refresh();
      timer = setInterval(refresh, 10000);
      window.addEventListener("resize", onResize);
    });
    onBeforeUnmount(() => {
      if (timer) clearInterval(timer);
      window.removeEventListener("resize", onResize);
      if (callsChart) callsChart.dispose();
    });
    return { ov, callsChartEl, fmtUptime, force, starting, runNow, fmtTs, statusType, statusText };
  },
  template: `
  <div v-if="ov">
    <div class="page-title">仪表盘</div>

    <el-row :gutter="14" class="stat-cards">
      <el-col :span="6"><el-card shadow="never" class="stat-card">
        <div class="num">{{ ov.requests_24h.total }}</div><div class="label">24 小时调用</div>
        <div class="muted">近 1 小时 {{ ov.requests_1h.total }} 次</div>
      </el-card></el-col>
      <el-col :span="6"><el-card shadow="never" class="stat-card">
        <div class="num" :class="ov.requests_24h.success_rate !== null && ov.requests_24h.success_rate < 95 ? 'warn' : ''">
          {{ ov.requests_24h.success_rate === null ? "-" : ov.requests_24h.success_rate + "%" }}</div>
        <div class="label">24 小时成功率</div>
        <div class="muted">4xx {{ ov.requests_24h.client_errors }} / 5xx {{ ov.requests_24h.server_errors }}</div>
      </el-card></el-col>
      <el-col :span="6"><el-card shadow="never" class="stat-card">
        <div class="num">{{ ov.requests_24h.latency_p95_ms }} ms</div><div class="label">延迟 P95 (24h)</div>
        <div class="muted">P50 {{ ov.requests_24h.latency_p50_ms }}ms · 均值 {{ ov.requests_24h.latency_avg_ms }}ms</div>
      </el-card></el-col>
      <el-col :span="6"><el-card shadow="never" class="stat-card">
        <div class="num date" :class="ov.data.stale ? 'bad' : ''">{{ ov.data.ready_date || '尚无数据' }}</div>
        <div class="label">最新数据日（期望 {{ ov.data.expected_date || '-' }}）</div>
        <div class="muted">
          <el-tag v-if="ov.data.pipeline.running" type="primary" size="small">流水线运行中</el-tag>
          <el-tag v-else-if="ov.data.stale" type="warning" size="small">数据落后</el-tag>
          <el-tag v-else type="success" size="small">已就绪</el-tag>
        </div>
      </el-card></el-col>
    </el-row>

    <el-card shadow="never" class="chart-card">
      <template #header><b>调用量与延迟趋势（近 24 小时，北京时间）</b></template>
      <div ref="callsChartEl" class="chart"></div>
    </el-card>

    <el-row :gutter="14">
      <el-col :span="9">
        <el-card shadow="never" class="chart-card">
          <template #header>
            <b>数据流水线</b>
            <span style="float:right">
              <el-checkbox v-model="force" size="small" style="margin-right:8px">强制重建</el-checkbox>
              <el-button type="primary" size="small" :loading="starting" :disabled="ov.data.pipeline.running" @click="runNow">立即运行</el-button>
            </span>
          </template>
          <el-descriptions :column="1" size="small">
            <el-descriptions-item label="正在运行">
              <template v-if="ov.data.pipeline.running">
                {{ ov.data.pipeline.current?.stage }} {{ ov.data.pipeline.current?.message }}
                <div class="muted">{{ ov.data.pipeline.current?.trigger }} 触发 · 已运行 {{ ov.data.pipeline.current?.elapsed_s }} 秒 · 详细进度见「数据与流水线」</div>
              </template>
              <span v-else class="muted">空闲</span>
            </el-descriptions-item>
            <el-descriptions-item label="最近一次" v-if="ov.data.pipeline.last">
              <el-tag :type="statusType(ov.data.pipeline.last.status)" size="small">{{ statusText(ov.data.pipeline.last.status) }}</el-tag>
              <span style="margin-left:6px">{{ ov.data.pipeline.last.trigger }} · {{ fmtTs(ov.data.pipeline.last.finished_at) }} · 用时 {{ ov.data.pipeline.last.duration_s }} 秒</span>
              <div class="muted" style="word-break:break-all">{{ ov.data.pipeline.last.error || ov.data.pipeline.last.message || '-' }}</div>
            </el-descriptions-item>
            <el-descriptions-item label="调度" v-if="ov.data.pipeline.enabled">
              cron「{{ ov.data.pipeline.cron }}」，下次 {{ ov.data.pipeline.next_run || '-' }}；落后时补跑 {{ ov.data.pipeline.next_retry || '按间隔进行' }}
            </el-descriptions-item>
            <el-descriptions-item label="调度" v-else><span class="muted">定时任务已关闭（POOL5D_PIPELINE_ENABLED=false），只能手动运行</span></el-descriptions-item>
            <el-descriptions-item label="依赖">
              <el-tag :type="ov.data.mongo.ok ? 'success' : 'danger'" size="small" effect="plain">Mongo {{ ov.data.mongo.ok ? '正常' : '不通' }}</el-tag>
              <el-tag :type="ov.data.tushare.configured ? 'success' : 'danger'" size="small" effect="plain" style="margin-left:6px">Tushare {{ ov.data.tushare.configured ? '已配置' : '未配置' }}</el-tag>
              <div class="muted" v-if="!ov.data.mongo.ok" style="word-break:break-all">{{ ov.data.mongo.detail }}</div>
            </el-descriptions-item>
          </el-descriptions>
        </el-card>
      </el-col>
      <el-col :span="7">
        <el-card shadow="never" class="chart-card">
          <template #header><b>当前模型</b></template>
          <template v-if="ov.model.loaded">
            <div><b>{{ ov.model.version }}</b> <span class="muted">{{ ov.model.name }}</span></div>
            <div class="muted mt">训练区间 {{ ov.model.train_start }} ~ {{ ov.model.train_end }} · {{ ov.model.n_models }} 个模型 · {{ ov.model.n_features }} 个特征</div>
            <div class="muted">训练域 {{ ov.model.universe }} · 特征集 {{ ov.model.feature_set }} · 建议持仓 {{ ov.model.topk }} 只</div>
            <div class="muted">加载于 {{ ov.model.loaded_at }}</div>
          </template>
          <el-alert v-else type="error" :closable="false" show-icon title="模型未加载" :description="ov.model.error"></el-alert>
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card shadow="never" class="chart-card">
          <template #header><b>用量排行（24h）</b></template>
          <div class="muted">按密钥</div>
          <div v-for="t in ov.top_keys" :key="'k' + t.name" class="muted mt" style="color:#303133">
            <el-text size="small">{{ t.name }}</el-text>
            <el-tag size="small" style="float:right">{{ t.count }}</el-tag>
          </div>
          <el-divider style="margin:10px 0"></el-divider>
          <div class="muted">按打分日</div>
          <div v-for="t in ov.top_dates" :key="'d' + t.name" class="muted mt" style="color:#303133">
            <el-text size="small">{{ t.name }}</el-text>
            <el-tag size="small" type="info" style="float:right">{{ t.count }}</el-tag>
          </div>
          <template v-if="ov.top_errors.length">
            <el-divider style="margin:10px 0"></el-divider>
            <div class="muted">常见错误</div>
            <div v-for="t in ov.top_errors" :key="'e' + t.name" class="muted mt" style="color:#f56c6c; word-break:break-all">
              {{ t.name }} × {{ t.count }}
            </div>
          </template>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" class="chart-card">
      <div class="muted">
        运行时长 {{ fmtUptime(ov.service.uptime_s) }} · 版本 v{{ ov.service.version }} · 环境 {{ ov.service.env }}
        · 数据卷 {{ ov.system.disk ? (ov.system.disk.used_gb + ' / ' + ov.system.disk.total_gb + ' GB') : '-' }}
        · 内存 {{ ov.system.memory ? (ov.system.memory.used_gb + ' / ' + ov.system.memory.total_gb + ' GB') : '-' }}
        · <a href="/api/docs" target="_blank">接口文档</a>
      </div>
    </el-card>
  </div>`,
};

// ---------------------------------------------------------------- 数据与流水线
const DataView = {
  setup() {
    const data = ref(null);
    const lines = ref([]);
    const scoreDate = ref("");
    const scoreLimit = ref(30);
    const scores = ref(null);
    const logBox = ref(null);
    const starting = ref(false);
    let timer = null;
    const logText = computed(() => lines.value.join("\n") || "（暂无日志）");

    const loadScores = async () => {
      if (!scoreDate.value) return;
      try {
        scores.value = await api("GET", `/api/admin/data/scores?date=${scoreDate.value}&limit=${scoreLimit.value}`);
      } catch (e) {
        scores.value = null;
        toast(e);
      }
    };
    const refresh = async (quiet) => {
      try {
        data.value = await api("GET", "/api/admin/data");
        lines.value = (await api("GET", "/api/admin/pipeline/logs?lines=300")).lines;
        if (!scoreDate.value && data.value.ready_date) {
          scoreDate.value = data.value.ready_date;
          await loadScores();
        }
      } catch (e) {
        if (!quiet) toast(e);
      }
      await nextTick();
      if (logBox.value) logBox.value.scrollTop = logBox.value.scrollHeight;
    };
    const runNow = async () => {
      starting.value = true;
      try {
        await api("POST", "/api/admin/pipeline/run", { force: false });
        ElementPlus.ElMessage.success("流水线已启动");
        await refresh(true);
      } catch (e) {
        toast(e);
      } finally {
        starting.value = false;
      }
    };
    onMounted(async () => {
      await refresh(false);
      timer = setInterval(() => refresh(true), 5000);
    });
    onBeforeUnmount(() => clearInterval(timer));
    return { data, scoreDate, scoreLimit, scores, logBox, logText, starting, loadScores, runNow, fmtTs, num, pct, statusType, statusText };
  },
  template: `
  <div v-if="data">
    <div class="page-title">数据与流水线
      <el-button type="primary" size="small" style="float:right" :loading="starting" :disabled="data.pipeline.running" @click="runNow">立即运行</el-button>
    </div>

    <el-card shadow="never" class="chart-card">
      <template #header><b>运行状态</b></template>
      <el-descriptions :column="3" size="small" border>
        <el-descriptions-item label="最新数据日">{{ data.ready_date || '尚无' }}</el-descriptions-item>
        <el-descriptions-item label="窗口起点">{{ data.state.window_start || '-' }}</el-descriptions-item>
        <el-descriptions-item label="交易日历来源">{{ data.calendar.source || '-' }}</el-descriptions-item>
        <el-descriptions-item label="股票数">{{ data.state.n_stocks ?? '-' }}</el-descriptions-item>
        <el-descriptions-item label="特征集">{{ data.state.feature_set || '-' }}</el-descriptions-item>
        <el-descriptions-item label="数据集">{{ data.state.current || '-' }}</el-descriptions-item>
        <el-descriptions-item label="正在运行">
          <template v-if="data.pipeline.running">
            <el-tag type="primary" size="small">{{ data.pipeline.current?.stage }}</el-tag>
            {{ data.pipeline.current?.message }} <span class="muted">已运行 {{ data.pipeline.current?.elapsed_s }} 秒（{{ data.pipeline.current?.trigger }}）</span>
          </template>
          <span v-else class="muted">空闲</span>
        </el-descriptions-item>
        <el-descriptions-item label="下次定时">{{ data.pipeline.scheduler?.next_run || '-' }}</el-descriptions-item>
        <el-descriptions-item label="下次补跑">{{ data.pipeline.scheduler?.next_retry || '-' }}</el-descriptions-item>
      </el-descriptions>
    </el-card>

    <el-row :gutter="14">
      <el-col :span="14">
        <el-card shadow="never" class="chart-card">
          <template #header><b>默认打分表预览</b>
            <span style="float:right; display:inline-flex; gap:8px; align-items:center">
              <el-date-picker v-model="scoreDate" type="date" value-format="YYYY-MM-DD" placeholder="打分日" size="small" style="width:150px"
                @change="loadScores"></el-date-picker>
              <el-input-number v-model="scoreLimit" :min="5" :max="200" :step="10" size="small" style="width:110px" @change="loadScores"></el-input-number>
            </span>
          </template>
          <el-table v-if="scores" :data="scores.scores" size="small" max-height="420">
            <el-table-column prop="rank" label="#" width="48"></el-table-column>
            <el-table-column prop="ts_code" label="代码" width="100"></el-table-column>
            <el-table-column prop="name" label="名称" min-width="90" show-overflow-tooltip></el-table-column>
            <el-table-column label="分数" width="80"><template #default="{row}"><span class="score">{{ num(row.score) }}</span></template></el-table-column>
            <el-table-column label="域内分位" width="84"><template #default="{row}">{{ num(row.domain_pct, 3) }}</template></el-table-column>
            <el-table-column label="持仓" width="64">
              <template #default="{row}">
                <el-tag v-if="row.suggest_hold" type="success" size="small">持仓</el-tag>
              </template>
            </el-table-column>
            <el-table-column label="池/U2" width="80">
              <template #default="{row}">
                <el-tag v-if="row.in_pool" size="small" effect="plain">池</el-tag>
                <el-tag v-if="row.in_u2" size="small" effect="plain" type="info">U2</el-tag>
              </template>
            </el-table-column>
            <el-table-column label="收盘" width="80"><template #default="{row}">{{ num(row.detail?.close, 2) }}</template></el-table-column>
            <el-table-column label="涨跌幅" width="78"><template #default="{row}">{{ pct(row.detail?.pct_chg) }}</template></el-table-column>
            <el-table-column label="20日额(亿)" width="92"><template #default="{row}">{{ num(row.detail?.amt20_yi, 1) }}</template></el-table-column>
            <el-table-column label="流通市值(亿)" width="100"><template #default="{row}">{{ num(row.detail?.circ_mv_yi, 0) }}</template></el-table-column>
          </el-table>
          <div v-else class="muted">没有可预览的打分表（数据还没初始化，或模型未加载）</div>
          <div class="muted mt" v-if="scores">
            模型 {{ scores.model.version }}（训练到 {{ scores.model.train_end }}，训练域 {{ scores.model.universe }}）；
            当日 U2 {{ scores.context.u2_size }} 只，股票池 {{ scores.context.pool_size }} 只，排名候选 {{ scores.context.n_ranked }} 只；
            共 {{ scores.total }} 行，显示前 {{ scores.scores.length }} 行。分数是股票池内的相对秩分位，不跨批次可比。
          </div>
        </el-card>
      </el-col>
      <el-col :span="10">
        <el-card shadow="never" class="chart-card">
          <template #header><b>快照（最近 {{ data.snapshots.recent.length }} 个交易日）</b></template>
          <el-table :data="data.snapshots.recent" size="small" max-height="300">
            <el-table-column prop="date" label="日期" width="104"></el-table-column>
            <el-table-column prop="n_rows" label="有行情" width="76"></el-table-column>
            <el-table-column prop="u2_size" label="U2" width="66"></el-table-column>
            <el-table-column prop="pool_size" label="股票池" width="72"></el-table-column>
            <el-table-column prop="built_at" label="生成时间" min-width="140"></el-table-column>
          </el-table>
        </el-card>
        <el-card shadow="never" class="chart-card">
          <template #header><b>Mongo 收盘价对账</b></template>
          <template v-if="data.reconcile && data.reconcile.date">
            <el-tag :type="data.reconcile.ok ? 'success' : 'danger'" size="small">{{ data.reconcile.ok ? '一致' : '有差异' }}</el-tag>
            <span style="margin-left:8px">{{ data.reconcile.date }}：比对 {{ data.reconcile.n_compared }} 只，差异 {{ data.reconcile.n_mismatch }} 只</span>
            <div class="muted mt">服务 {{ data.reconcile.n_service }} 只 / Mongo {{ data.reconcile.n_mongo }} 只（未复权收盘价，容差 0.0051 元）· {{ data.reconcile.checked_at }}</div>
            <div v-for="e in (data.reconcile.examples || [])" :key="e[0]" class="muted mono">{{ e[0] }}：服务 {{ e[1] }} / Mongo {{ e[2] }}</div>
          </template>
          <div v-else class="muted">还没有对账记录（首次成功运行后出现；或已关闭 reconcile_mongo）</div>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" class="chart-card">
      <template #header><b>运行历史</b></template>
      <el-table :data="data.pipeline.runs" size="small" max-height="260" empty-text="还没有运行记录">
        <el-table-column label="开始" width="150"><template #default="{row}">{{ fmtTs(row.started_at) }}</template></el-table-column>
        <el-table-column prop="trigger" label="触发" width="84"></el-table-column>
        <el-table-column label="状态" width="110">
          <template #default="{row}"><el-tag :type="statusType(row.status)" size="small">{{ statusText(row.status) }}</el-tag></template>
        </el-table-column>
        <el-table-column prop="target_date" label="目标日" width="104"></el-table-column>
        <el-table-column prop="ready_date" label="数据日" width="104"></el-table-column>
        <el-table-column label="用时(秒)" width="84"><template #default="{row}">{{ row.duration_s }}</template></el-table-column>
        <el-table-column prop="error" label="说明" min-width="200" show-overflow-tooltip></el-table-column>
      </el-table>
    </el-card>

    <el-card shadow="never" class="chart-card">
      <template #header><b>流水线日志</b><span class="muted" style="float:right">每 5 秒刷新 · 完整日志在 logs/pipeline.log</span></template>
      <div ref="logBox" class="log-box">{{ logText }}</div>
    </el-card>
  </div>`,
};

// ---------------------------------------------------------------- 模型
const ModelsView = {
  setup() {
    const data = ref(null);
    let timer = null;
    const refresh = async () => {
      try {
        data.value = await api("GET", "/api/admin/models");
      } catch (e) {
        toast(e);
      }
    };
    onMounted(refresh);
    timer = setInterval(refresh, 5000);
    onBeforeUnmount(() => clearInterval(timer));
    const pin = async (v) => {
      try {
        await api("POST", "/api/admin/models/pin", { version: v });
        ElementPlus.ElMessage.success(v ? `已固定到 ${v}` : "已改为跟随 CURRENT");
        refresh();
      } catch (e) {
        toast(e);
      }
    };
    return { data, pin, fmtTs, statusType };
  },
  template: `
  <div v-if="data">
    <div class="page-title">模型管理</div>
    <el-alert v-if="data.status.error" type="error" :closable="false" show-icon style="margin-bottom:14px" :title="'加载异常：' + data.status.error"></el-alert>
    <el-card shadow="never" class="chart-card">
      <template #header><b>当前生效</b></template>
      <el-descriptions :column="3" size="small" border>
        <el-descriptions-item label="策略">
          <el-tag v-if="data.status.follow_current" size="small">跟随 CURRENT</el-tag>
          <el-tag v-else type="warning" size="small">固定在 {{ data.status.pin }}</el-tag>
        </el-descriptions-item>
        <el-descriptions-item label="CURRENT（宿主机）">{{ data.status.current || '不存在' }}</el-descriptions-item>
        <el-descriptions-item label="已加载">{{ data.status.active ? data.status.active.version + '（' + data.status.loaded_at + '）' : '无' }}</el-descriptions-item>
        <el-descriptions-item label="训练区间">{{ data.status.active ? data.status.active.train_start + ' ~ ' + data.status.active.train_end : '-' }}</el-descriptions-item>
        <el-descriptions-item label="训练域 / 特征集">{{ data.status.active ? data.status.active.universe + ' / ' + data.status.active.feature_set : '-' }}</el-descriptions-item>
        <el-descriptions-item label="模型数 / 特征数">{{ data.status.active ? data.status.active.n_models + ' / ' + data.status.active.n_features : '-' }}</el-descriptions-item>
        <el-descriptions-item label="模型目录" :span="3"><span class="mono">{{ data.status.models_dir }}</span></el-descriptions-item>
      </el-descriptions>
      <div class="muted mt">重训（python -m pool5d retrain）和回滚都在宿主机上改 /models 里的 CURRENT；服务每 30 秒看一眼，变了就加载新包。「固定」用于临时压住 CURRENT，排查完记得切回。</div>
    </el-card>

    <el-card shadow="never" class="chart-card">
      <template #header><b>可用版本（{{ data.versions.length }}）</b></template>
      <el-table :data="data.versions" size="small" empty-text="模型目录里没有模型包">
        <el-table-column prop="version" label="版本" width="110"></el-table-column>
        <el-table-column prop="name" label="名称" min-width="140" show-overflow-tooltip></el-table-column>
        <el-table-column prop="train_end" label="训练截止" width="104"></el-table-column>
        <el-table-column prop="universe" label="训练域" width="76"></el-table-column>
        <el-table-column prop="feature_set" label="特征集" width="76"></el-table-column>
        <el-table-column prop="topk" label="topk" width="60"></el-table-column>
        <el-table-column label="标记" width="190">
          <template #default="{row}">
            <el-tag v-if="row.loaded" type="success" size="small">已加载</el-tag>
            <el-tag v-if="row.is_current" size="small" style="margin-left:4px">CURRENT</el-tag>
            <el-tag v-if="row.pinned" type="warning" size="small" style="margin-left:4px">已固定</el-tag>
          </template>
        </el-table-column>
        <el-table-column label="操作" width="150" fixed="right">
          <template #default="{row}">
            <el-button v-if="!row.pinned" size="small" text type="primary" @click="pin(row.version)">固定到这一版</el-button>
            <el-button v-else size="small" text @click="pin('')">跟随 CURRENT</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-card shadow="never" class="chart-card">
      <template #header><b>加载记录</b></template>
      <el-table :data="data.status.events.slice().reverse()" size="small" max-height="300" empty-text="暂无记录">
        <el-table-column label="时间" width="150"><template #default="{row}">{{ row.at }}</template></el-table-column>
        <el-table-column label="事件" width="80">
          <template #default="{row}">
            <el-tag :type="statusType(row.kind)" size="small">{{ { load: '加载', error: '失败', pin: '固定', unpin: '跟随' }[row.kind] || row.kind }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="version" label="版本" width="110"></el-table-column>
        <el-table-column prop="detail" label="说明" min-width="260" show-overflow-tooltip></el-table-column>
      </el-table>
    </el-card>
  </div>`,
};

// ---------------------------------------------------------------- API 密钥
const KeysView = {
  setup() {
    const keys = ref([]);
    const loading = ref(false);
    const createVisible = ref(false);
    const created = ref(null); // { key, plaintext }
    const usageVisible = ref(false);
    const usage = ref(null);
    const editVisible = ref(false);
    const editForm = reactive({ id: 0, name: "", note: "", enabled: true, rate_limit_per_min: 0, daily_quota: 0 });
    const createForm = reactive({ name: "", note: "", rate_limit_per_min: 60, daily_quota: 0, expires_days: null });

    const refresh = async () => {
      loading.value = true;
      try {
        keys.value = (await api("GET", "/api/admin/keys")).keys;
      } catch (e) {
        toast(e);
      } finally {
        loading.value = false;
      }
    };
    onMounted(refresh);

    const doCreate = async () => {
      try {
        created.value = await api("POST", "/api/admin/keys", { ...createForm, expires_days: createForm.expires_days || null });
        createVisible.value = false;
        ElementPlus.ElMessage.success("密钥已创建，请立即复制保存（仅展示一次）");
        Object.assign(createForm, { name: "", note: "", rate_limit_per_min: 60, daily_quota: 0, expires_days: null });
        refresh();
      } catch (e) {
        toast(e);
      }
    };
    const copyKey = async () => {
      try {
        await navigator.clipboard.writeText(created.value.plaintext);
        ElementPlus.ElMessage.success("已复制到剪贴板");
      } catch {
        ElementPlus.ElMessage.warning("复制失败，请手动选择复制");
      }
    };
    const openEdit = (row) => {
      Object.assign(editForm, {
        id: row.id, name: row.name, note: row.note, enabled: row.enabled,
        rate_limit_per_min: row.rate_limit_per_min, daily_quota: row.daily_quota,
      });
      editVisible.value = true;
    };
    const doEdit = async () => {
      try {
        await api("PATCH", "/api/admin/keys/" + editForm.id, {
          name: editForm.name, note: editForm.note, enabled: editForm.enabled,
          rate_limit_per_min: editForm.rate_limit_per_min, daily_quota: editForm.daily_quota,
        });
        editVisible.value = false;
        ElementPlus.ElMessage.success("已保存");
        refresh();
      } catch (e) {
        toast(e);
      }
    };
    const revoke = async (row) => {
      try {
        await ElementPlus.ElMessageBox.confirm(`确定吊销密钥「${row.name}」？吊销后立即失效且不可恢复`, "吊销确认", { type: "warning" });
        await api("DELETE", "/api/admin/keys/" + row.id);
        ElementPlus.ElMessage.success("已吊销");
        refresh();
      } catch (e) {
        if (e !== "cancel" && e !== "close" && e && e.message) toast(e);
      }
    };
    const toggleEnabled = async (row) => {
      try {
        await api("PATCH", "/api/admin/keys/" + row.id, { enabled: row.enabled });
        refresh();
      } catch (e) {
        toast(e);
        refresh();
      }
    };
    const showUsage = async (row) => {
      try {
        usage.value = await api("GET", `/api/admin/keys/${row.id}/usage?limit=100`);
        usageVisible.value = true;
      } catch (e) {
        toast(e);
      }
    };

    return {
      keys, loading, createVisible, createForm, created, doCreate, copyKey,
      editVisible, editForm, openEdit, doEdit, revoke, toggleEnabled,
      usageVisible, usage, showUsage, fmtTs, statusType,
    };
  },
  template: `
  <div>
    <div class="page-title">API 密钥管理
      <el-button type="primary" size="small" style="float:right" @click="createVisible = true">+ 签发新密钥</el-button>
    </div>
    <el-card shadow="never">
      <el-table :data="keys" v-loading="loading" size="default">
        <el-table-column prop="name" label="名称" min-width="130"></el-table-column>
        <el-table-column prop="key_prefix" label="密钥前缀" width="130">
          <template #default="{row}"><span class="mono">{{ row.key_prefix }}…</span></template>
        </el-table-column>
        <el-table-column label="状态" width="90">
          <template #default="{row}">
            <el-tag v-if="row.revoked" type="danger" size="small">已吊销</el-tag>
            <el-switch v-else :model-value="row.enabled" @change="row.enabled = !row.enabled; toggleEnabled(row)" size="small"></el-switch>
          </template>
        </el-table-column>
        <el-table-column label="限速/分钟" width="95">
          <template #default="{row}">{{ row.rate_limit_per_min || '不限' }}</template>
        </el-table-column>
        <el-table-column label="日配额" width="90">
          <template #default="{row}">{{ row.daily_quota || '不限' }}</template>
        </el-table-column>
        <el-table-column label="过期时间" width="150">
          <template #default="{row}">{{ row.expires_at ? fmtTs(row.expires_at) : '永久' }}</template>
        </el-table-column>
        <el-table-column label="累计调用" width="90">
          <template #default="{row}">{{ row.total_calls }}</template>
        </el-table-column>
        <el-table-column label="最近使用" width="150">
          <template #default="{row}">{{ fmtTs(row.last_used_at) }}</template>
        </el-table-column>
        <el-table-column label="操作" width="200" fixed="right">
          <template #default="{row}">
            <el-button size="small" text type="primary" @click="showUsage(row)">用量</el-button>
            <el-button size="small" text @click="openEdit(row)">编辑</el-button>
            <el-button v-if="!row.revoked" size="small" text type="danger" @click="revoke(row)">吊销</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog v-model="createVisible" title="签发新密钥" width="480px">
      <el-form :model="createForm" label-width="100px">
        <el-form-item label="名称" required><el-input v-model="createForm.name" placeholder="如: tradingagents-cn"></el-input></el-form-item>
        <el-form-item label="备注"><el-input v-model="createForm.note" type="textarea" :rows="2"></el-input></el-form-item>
        <el-form-item label="限速(次/分)"><el-input-number v-model="createForm.rate_limit_per_min" :min="0" :max="10000"></el-input-number>
          <div class="muted">0 = 不限制</div></el-form-item>
        <el-form-item label="日配额(次)"><el-input-number v-model="createForm.daily_quota" :min="0" :max="10000000"></el-input-number>
          <div class="muted">0 = 不限制</div></el-form-item>
        <el-form-item label="有效天数"><el-input-number v-model="createForm.expires_days" :min="1" :max="3650" placeholder="留空=永久"></el-input-number>
          <div class="muted">留空 = 永久有效</div></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="createVisible = false">取消</el-button>
        <el-button type="primary" @click="doCreate">签发</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="editVisible" title="编辑密钥" width="460px">
      <el-form :model="editForm" label-width="100px">
        <el-form-item label="名称"><el-input v-model="editForm.name"></el-input></el-form-item>
        <el-form-item label="备注"><el-input v-model="editForm.note" type="textarea" :rows="2"></el-input></el-form-item>
        <el-form-item label="启用"><el-switch v-model="editForm.enabled"></el-switch></el-form-item>
        <el-form-item label="限速(次/分)"><el-input-number v-model="editForm.rate_limit_per_min" :min="0" :max="10000"></el-input-number></el-form-item>
        <el-form-item label="日配额(次)"><el-input-number v-model="editForm.daily_quota" :min="0" :max="10000000"></el-input-number></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="editVisible = false">取消</el-button>
        <el-button type="primary" @click="doEdit">保存</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="usageVisible" :title="'用量明细 - ' + (usage?.key?.name || '')" width="900px">
      <el-descriptions v-if="usage" :column="3" size="small" border>
        <el-descriptions-item label="今日调用">{{ usage.today_calls }}</el-descriptions-item>
        <el-descriptions-item label="累计调用">{{ usage.key.total_calls }}</el-descriptions-item>
        <el-descriptions-item label="限速">{{ usage.key.rate_limit_per_min || '不限' }}/分钟</el-descriptions-item>
      </el-descriptions>
      <el-table v-if="usage" :data="usage.recent_logs" size="small" class="mt" max-height="420">
        <el-table-column label="时间" width="150"><template #default="{row}">{{ fmtTs(row.ts) }}</template></el-table-column>
        <el-table-column prop="endpoint" label="接口" width="150"></el-table-column>
        <el-table-column label="状态" width="70">
          <template #default="{row}">
            <el-tag :type="row.status_code < 400 ? 'success' : 'danger'" size="small">{{ row.status_code }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="latency_ms" label="耗时ms" width="80"></el-table-column>
        <el-table-column prop="model" label="模型" width="100"></el-table-column>
        <el-table-column prop="date" label="打分日" width="100"></el-table-column>
        <el-table-column label="只数" width="110"><template #default="{row}">{{ row.n_scored ?? '-' }} / {{ row.n_instruments ?? '-' }}</template></el-table-column>
        <el-table-column prop="error" label="错误" min-width="160" show-overflow-tooltip></el-table-column>
      </el-table>
    </el-dialog>

    <el-dialog v-if="created" :model-value="true" title="新密钥已生成" width="520px" :close-on-click-modal="false" @update:model-value="created = null">
      <el-alert type="warning" :closable="false" title="明文密钥仅此一次展示，请立即复制保存！" show-icon></el-alert>
      <div class="key-plaintext mono">{{ created.plaintext }}</div>
      <div class="muted">调用方式：请求头携带 <code>X-API-Key</code>，值就是上面这串明文</div>
      <template #footer>
        <el-button @click="copyKey">复制密钥</el-button>
        <el-button type="primary" @click="created = null">我已保存</el-button>
      </template>
    </el-dialog>
  </div>`,
};

// ---------------------------------------------------------------- 请求日志
const LogsView = {
  setup() {
    const logs = ref([]);
    const keys = ref([]);
    const loading = ref(false);
    const filter = reactive({ limit: 100, status: "", key_id: null, date: "" });
    let timer = null;
    const refresh = async () => {
      loading.value = true;
      try {
        const q = new URLSearchParams({ limit: String(filter.limit) });
        if (filter.status) q.set("status", filter.status);
        if (filter.key_id) q.set("key_id", String(filter.key_id));
        if (filter.date) q.set("date", filter.date);
        logs.value = (await api("GET", "/api/admin/logs?" + q.toString())).logs;
      } catch (e) {
        toast(e);
      } finally {
        loading.value = false;
      }
    };
    onMounted(async () => {
      try {
        keys.value = (await api("GET", "/api/admin/keys")).keys;
      } catch (e) {
        toast(e);
      }
      await refresh();
      timer = setInterval(refresh, 15000);
    });
    onBeforeUnmount(() => clearInterval(timer));
    return { logs, keys, loading, filter, refresh, fmtTs, statusType };
  },
  template: `
  <div>
    <div class="page-title">请求日志</div>
    <el-card shadow="never">
      <div style="margin-bottom:12px; display:flex; gap:10px; flex-wrap:wrap; align-items:center">
        <el-select v-model="filter.status" placeholder="状态" clearable style="width:150px" @change="refresh">
          <el-option label="成功（<400）" value="ok"></el-option>
          <el-option label="失败（>=400）" value="error"></el-option>
          <el-option label="401 未鉴权" value="401"></el-option>
          <el-option label="409 数据未就绪/落后" value="409"></el-option>
          <el-option label="422 参数错误" value="422"></el-option>
          <el-option label="429 限流/配额" value="429"></el-option>
          <el-option label="500 服务错误" value="500"></el-option>
        </el-select>
        <el-select v-model="filter.key_id" placeholder="密钥" clearable style="width:180px" @change="refresh">
          <el-option v-for="k in keys" :key="k.id" :label="k.name" :value="k.id"></el-option>
        </el-select>
        <el-date-picker v-model="filter.date" type="date" value-format="YYYY-MM-DD" placeholder="打分日" clearable style="width:160px" @change="refresh"></el-date-picker>
        <el-input-number v-model="filter.limit" :min="10" :max="500" :step="50" style="width:130px" @change="refresh"></el-input-number>
        <el-button @click="refresh" :loading="loading">刷新</el-button>
        <span class="muted">每 15 秒自动刷新；日志按保留期清理（见系统配置）</span>
      </div>
      <el-table :data="logs" v-loading="loading" size="small" max-height="640" empty-text="暂无日志">
        <el-table-column label="时间" width="150"><template #default="{row}">{{ fmtTs(row.ts) }}</template></el-table-column>
        <el-table-column prop="api_key_name" label="密钥" width="130" show-overflow-tooltip></el-table-column>
        <el-table-column prop="endpoint" label="接口" width="150"></el-table-column>
        <el-table-column label="状态" width="70">
          <template #default="{row}">
            <el-tag :type="row.status_code < 400 ? 'success' : 'danger'" size="small">{{ row.status_code }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column label="耗时ms" width="80"><template #default="{row}">{{ row.latency_ms }}</template></el-table-column>
        <el-table-column prop="model" label="模型" width="100"></el-table-column>
        <el-table-column prop="date" label="打分日" width="100"></el-table-column>
        <el-table-column label="打分只数/清单只数" width="140">
          <template #default="{row}">{{ row.n_scored ?? '-' }} / {{ row.n_instruments ?? '-' }}</template>
        </el-table-column>
        <el-table-column prop="client_ip" label="来源" width="120"></el-table-column>
        <el-table-column prop="error" label="错误" min-width="220" show-overflow-tooltip></el-table-column>
      </el-table>
    </el-card>
  </div>`,
};

// ---------------------------------------------------------------- 配置
const ConfigView = {
  setup() {
    const items = ref([]);
    const envRows = ref([]);
    const warnings = ref([]);
    const saving = ref(false);
    const refresh = async () => {
      try {
        const r = await api("GET", "/api/admin/config");
        items.value = r.config.map((c) => ({ ...c, draft: c.value }));
        warnings.value = r.warnings;
        envRows.value = Object.entries(r.env).map(([k, v]) => {
          let text;
          if (v && typeof v === "object") text = v.set ? "已配置" : "未配置";
          else if (typeof v === "boolean") text = v ? "是" : "否";
          else if (v === null || v === "") text = "-";
          else text = String(v);
          return { k, text, secret: v && typeof v === "object" };
        });
      } catch (e) {
        toast(e);
      }
    };
    onMounted(refresh);
    const save = async () => {
      saving.value = true;
      try {
        const payload = {};
        for (const it of items.value) payload[it.key] = it.draft;
        await api("PUT", "/api/admin/config", payload);
        ElementPlus.ElMessage.success("配置已保存并生效");
        refresh();
      } catch (e) {
        toast(e);
      } finally {
        saving.value = false;
      }
    };
    return { items, envRows, warnings, saving, save };
  },
  template: `
  <div>
    <div class="page-title">系统配置
      <el-button type="primary" size="small" style="float:right" :loading="saving" @click="save">保存全部</el-button>
    </div>
    <el-alert v-for="(w, i) in warnings" :key="i" type="warning" :closable="false" show-icon style="margin-bottom:8px" :title="w"></el-alert>
    <el-card shadow="never" class="chart-card">
      <template #header><b>运行时配置（保存即生效，不用重启）</b></template>
      <el-form label-width="200px">
        <el-form-item v-for="it in items" :key="it.key" :label="it.key">
          <div style="width:100%">
            <el-switch v-if="it.type === 'bool'" v-model="it.draft"></el-switch>
            <el-input-number v-else-if="it.type === 'int'" v-model="it.draft" :min="it.min" :max="it.max" style="width:200px"></el-input-number>
            <el-input v-else v-model="it.draft" style="width:320px" :placeholder="it.type === 'cron' ? '分 时 日 月 周，如 0 17 * * mon-fri' : ''"></el-input>
            <span class="muted" style="margin-left:10px">默认 {{ it.default === '' ? '（空）' : it.default }}</span>
            <div class="muted">{{ it.desc }}</div>
          </div>
        </el-form-item>
      </el-form>
    </el-card>
    <el-card shadow="never" class="chart-card">
      <template #header><b>环境变量（来自 .env / POOL5D_*，改了要重启服务）</b></template>
      <div v-for="row in envRows" :key="row.k" class="env-item">
        <code>{{ row.k }}</code> = <span :class="{ muted: row.secret }">{{ row.text }}</span>
        <el-tag v-if="row.secret" size="small" type="info" style="margin-left:6px">不回显</el-tag>
      </div>
    </el-card>
  </div>`,
};

// ---------------------------------------------------------------- 自检
const SelftestView = {
  setup() {
    const running = ref(false);
    const result = ref(null);
    const run = async () => {
      running.value = true;
      result.value = null;
      try {
        result.value = await api("POST", "/api/admin/selftest");
      } catch (e) {
        toast(e);
      } finally {
        running.value = false;
      }
    };
    return { running, result, run, fmtTs };
  },
  template: `
  <div>
    <div class="page-title">服务自检
      <el-button type="primary" size="small" style="float:right" :loading="running" @click="run">
        {{ running ? '检测中...' : '▶ 立即执行自检' }}
      </el-button>
    </div>
    <el-card shadow="never">
      <template v-if="!result && !running">
        <el-empty description="点击右上角按钮执行自检：模型包 / 特征快照 / 冒烟评分 / Mongo 连接 / Tushare 配置 / 数据卷 / 数据库 / 流水线"></el-empty>
      </template>
      <template v-else-if="running">
        <el-skeleton :rows="6" animated></el-skeleton>
      </template>
      <template v-else>
        <el-result :icon="result.passed ? 'success' : 'error'" :title="result.summary" :sub-title="'总耗时 ' + result.total_ms + 'ms · ' + fmtTs(result.ran_at)"></el-result>
        <div v-for="c in result.checks" :key="c.name" class="selftest-item">
          <el-tag :type="c.passed ? 'success' : 'danger'" size="small">{{ c.passed ? '通过' : '失败' }}</el-tag>
          <b style="margin-left:8px">{{ c.name }}</b>
          <span class="muted" style="float:right">{{ c.latency_ms }}ms</span>
          <div class="selftest-detail">{{ c.detail }}</div>
        </div>
      </template>
    </el-card>
  </div>`,
};

// ---------------------------------------------------------------- App root
const App = {
  components: { LoginView, Dashboard, DataView, ModelsView, KeysView, LogsView, ConfigView, SelftestView },
  setup() {
    const view = ref("dashboard");
    const menu = [
      { key: "dashboard", label: "仪表盘", icon: "Odometer" },
      { key: "data", label: "数据与流水线", icon: "DataAnalysis" },
      { key: "models", label: "模型管理", icon: "Box" },
      { key: "keys", label: "API 密钥", icon: "Key" },
      { key: "logs", label: "请求日志", icon: "List" },
      { key: "config", label: "系统配置", icon: "Setting" },
      { key: "selftest", label: "服务自检", icon: "CircleCheck" },
    ];
    const logout = () => {
      localStorage.removeItem(TOKEN_KEY);
      auth.token = "";
    };
    return { auth, view, menu, logout };
  },
  template: `
  <div style="height:100%">
    <LoginView v-if="!auth.token"></LoginView>
    <el-container v-else class="layout">
      <el-aside width="216px" class="aside">
        <div class="brand">📊 pool5d 控制台<small>评分服务管理后台</small></div>
        <el-menu :default-active="view" background-color="#1f2d3d" text-color="#cfd8e3" active-text-color="#ffffff" @select="(k) => view = k">
          <el-menu-item v-for="m in menu" :key="m.key" :index="m.key">
            <el-icon><component :is="m.icon"></component></el-icon>
            <span>{{ m.label }}</span>
          </el-menu-item>
        </el-menu>
        <div class="aside-footer">
          <el-button text size="small" style="color:#7f95ab" @click="logout">退出登录</el-button>
          · <a href="/api/docs" target="_blank">接口文档</a>
        </div>
      </el-aside>
      <el-main class="main">
        <Dashboard v-if="view==='dashboard'"></Dashboard>
        <DataView v-else-if="view==='data'"></DataView>
        <ModelsView v-else-if="view==='models'"></ModelsView>
        <KeysView v-else-if="view==='keys'"></KeysView>
        <LogsView v-else-if="view==='logs'"></LogsView>
        <ConfigView v-else-if="view==='config'"></ConfigView>
        <SelftestView v-else-if="view==='selftest'"></SelftestView>
      </el-main>
    </el-container>
  </div>`,
};

// ---------------------------------------------------------------- bootstrap
const app = createApp(App);
app.use(ElementPlus);
for (const [name, comp] of Object.entries(ElementPlusIconsVue)) app.component(name, comp);
app.mount("#app");
