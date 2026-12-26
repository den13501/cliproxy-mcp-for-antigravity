import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

type Protocol = "openai" | "anthropic";
type ReasoningEffort = "off" | "low" | "medium" | "high" | "xhigh";
type ConnectionMode = "env" | "manual" | "auto";

interface EndpointProfileItem {
  id: string;
  name: string;
  base_url: string;
}

interface ResolvedEndpointInfo {
  base_url: string;
  source: "env" | "manual" | "auto_lan" | "auto_fallback";
  label: string;
  endpoint_id?: string | null;
  latency_ms?: number | null;
  fallback_reason?: string | null;
}

interface ConnectionStateData {
  env_base_url: string;
  mode: ConnectionMode;
  active_endpoint_id?: string | null;
  auto_lan_endpoint_id?: string | null;
  endpoints: EndpointProfileItem[];
  resolved?: ResolvedEndpointInfo | null;
}

interface ModelInfoItem {
  id: string;
  owned_by?: string | null;
  context_window?: number | null;
  max_output_tokens?: number | null;
}

interface ModelSetting {
  protocol: Protocol;
  reasoning_effort: ReasoningEffort;
  max_tokens?: number | null;
}

interface PreferencesData {
  pinned_models: string[];
  model_settings: Record<string, Partial<ModelSetting>>;
}

interface UsageData {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
}

interface QueryResultItem {
  model: string;
  protocol?: string;
  reasoning_effort?: string;
  elapsed?: number;
  content?: string;
  reasoning?: string | null;
  usage?: UsageData | null;
  error?: string | null;
}

interface JobSummary {
  job_id: string;
  job_type?: "review" | "ask" | "chat";
  model: string;
  protocol: string;
  workspace_dir: string;
  focus?: string;
  explore_effort: string;
  final_effort: string;
  max_steps: number;
  is_background: boolean;
  status: "running" | "completed" | "failed" | "cancelled";
  phase: string;
  current_step: number;
  elapsed_seconds: number;
  tool_trace: string[];
  has_reasoning?: boolean;
  has_content?: boolean;
  has_result?: boolean;
  live_reasoning?: string;
  live_content?: string;
  result_text?: string | null;
  error?: string | null;
}

interface GeneratedImageItem {
  image_id: string;
  path: string;
  mime_type: string;
  bytes: number;
  model: string;
  size?: string | null;
  quality?: string | null;
  background?: string | null;
  elapsed?: number;
  prompt?: string;
  revised_prompt?: string | null;
}

interface RefImageAttachment {
  key: string;
  name: string;
  previewUrl: string;
  dataUrl?: string;
  imageId?: string;
}

interface StructuredPayload {
  mode?: "playground" | "compare" | "image";
  action?: "generate" | "edit";
  models?: Array<ModelInfoItem | string>;
  default_model?: string;
  default_image_model?: string;
  default_protocol?: string;
  preferences?: PreferencesData;
  connection?: ConnectionStateData;
  ok?: boolean;
  normalized_url?: string;
  latency_ms?: number | null;
  model_count?: number | null;
  jobs?: JobSummary[];
  job?: JobSummary;
  jobs_revision?: number;
  recent_images?: GeneratedImageItem[];
  images?: GeneratedImageItem[];
  data_url?: string;
  prompt?: string;
  model?: string;
  elapsed?: number;
  results?: QueryResultItem[];
  error?: string | null;
}

const app = new App({ name: "CLIProxy Playground", version: "1.2.0" }, {});

let allModels: ModelInfoItem[] = [];
let modelById = new Map<string, ModelInfoItem>();
let pinnedModels: string[] = [];
let modelSettings: Record<string, ModelSetting> = {};
let selectedModels: string[] = [];
let defaultProtocol: Protocol = "openai";
let defaultImageModel = "gpt-image-2.6";

let activeTab: "playground" | "image" | "monitor" = "playground";
let isInlineCompareMode = false;
let currentJobs: JobSummary[] = [];
let lastJobsRevision = -1;
let jobDetailCache = new Map<string, JobSummary>();
let expandedJobCards = new Map<string, boolean>();
let expandedJobFocus = new Set<string>();
let expandedJobTraces = new Map<string, boolean>();
let expandedJobReasoning = new Map<string, boolean>();
let expandedJobStream = new Map<string, boolean>();
let expandedJobReports = new Set<string>();
let autoRefreshJobs = true;
let pollTimer: number | null = null;
let pollInFlight = false;
let hasAutoSwitchedToMonitor = false;

let prefsSaveTimer: number | null = null;
let prefsSaveInFlight = false;
let prefsSavePending = false;
let prefsSaveRetries = 0;
let prevJobStatuses = new Map<string, JobSummary["status"]>();

let refImages: RefImageAttachment[] = [];
let studioImages: GeneratedImageItem[] = [];
let imageDataUrlCache = new Map<string, string>();
let isGeneratingImage = false;

let activeGroup: "all" | "gpt" | "claude" | "other" = "all";
let searchQuery = "";
let catalogExpanded = true;
let isRunning = false;
let canAttachContext = false;
let canSendMessage = false;

let connectionState: ConnectionStateData | null = null;
let connectionPanelOpen = false;
let connectionSaving = false;
let lastLoadError: string | null = null;
let editingEndpointId: string | null = null;
let endpointTestResults = new Map<string, { ok: boolean; text: string }>();

const elModelCount = document.getElementById("model-count")!;
const elBtnToggleCatalog = document.getElementById("btn-toggle-catalog") as HTMLButtonElement;
const elBtnConnection = document.getElementById("btn-connection") as HTMLButtonElement;
const elConnDot = document.getElementById("conn-dot")!;
const elConnLabel = document.getElementById("conn-label")!;
const elBtnRefresh = document.getElementById("btn-refresh") as HTMLButtonElement;
const elConnectionPanel = document.getElementById("connection-panel")!;
const elConnActiveBadge = document.getElementById("conn-active-badge")!;
const elConnActiveLatency = document.getElementById("conn-active-latency")!;
const elConnActiveUrl = document.getElementById("conn-active-url")!;
const elConnFallbackNote = document.getElementById("conn-fallback-note")!;
const elBtnConnReprobe = document.getElementById("btn-conn-reprobe") as HTMLButtonElement;
const elBtnConnClose = document.getElementById("btn-conn-close") as HTMLButtonElement;
const elConnModePills = document.getElementById("conn-mode-pills")!;
const elConnEndpointsList = document.getElementById("conn-endpoints-list")!;
const elConnFormTitle = document.getElementById("conn-form-title")!;
const elConnInputName = document.getElementById("conn-input-name") as HTMLInputElement;
const elConnInputUrl = document.getElementById("conn-input-url") as HTMLInputElement;
const elConnFormStatus = document.getElementById("conn-form-status")!;
const elBtnConnTest = document.getElementById("btn-conn-test") as HTMLButtonElement;
const elBtnConnCancelEdit = document.getElementById("btn-conn-cancel-edit") as HTMLButtonElement;
const elBtnConnSubmit = document.getElementById("btn-conn-submit") as HTMLButtonElement;
const elViewTabs = document.getElementById("view-tabs")!;
const elTabPlayground = document.getElementById("tab-playground") as HTMLButtonElement;
const elTabImage = document.getElementById("tab-image") as HTMLButtonElement;
const elTabMonitor = document.getElementById("tab-monitor") as HTMLButtonElement;
const elMonitorBadge = document.getElementById("monitor-badge")!;
const elImagePanel = document.getElementById("image-panel")!;
const elImgModelSelect = document.getElementById("img-model-select") as HTMLSelectElement;
const elImgSizeSelect = document.getElementById("img-size-select") as HTMLSelectElement;
const elImgQualitySelect = document.getElementById("img-quality-select") as HTMLSelectElement;
const elImgBgSelect = document.getElementById("img-bg-select") as HTMLSelectElement;
const elImgFormatSelect = document.getElementById("img-format-select") as HTMLSelectElement;
const elImgNSelect = document.getElementById("img-n-select") as HTMLSelectElement;
const elImgRefInput = document.getElementById("img-ref-input") as HTMLInputElement;
const elImgRefList = document.getElementById("img-ref-list")!;
const elImgOutputPath = document.getElementById("img-output-path") as HTMLInputElement;
const elImgPromptInput = document.getElementById("img-prompt-input") as HTMLTextAreaElement;
const elImgStatusText = document.getElementById("img-status-text")!;
const elBtnImgRun = document.getElementById("btn-img-run") as HTMLButtonElement;
const elImgGallery = document.getElementById("img-gallery")!;
const elMonitorPanel = document.getElementById("monitor-panel")!;
const elMonitorStatus = document.getElementById("monitor-status")!;
const elMonitorAutoRefresh = document.getElementById("monitor-auto-refresh") as HTMLInputElement;
const elBtnRefreshJobs = document.getElementById("btn-refresh-jobs") as HTMLButtonElement;
const elJobsList = document.getElementById("jobs-list")!;
const elPlaygroundPanel = document.getElementById("playground-panel")!;
const elPinnedSection = document.getElementById("pinned-section")!;
const elPinnedList = document.getElementById("pinned-list")!;
const elCatalogSection = document.getElementById("catalog-section")!;
const elModelSearch = document.getElementById("model-search") as HTMLInputElement;
const elFilterPills = document.getElementById("filter-pills")!;
const elModelList = document.getElementById("model-list")!;
const elSelectedSection = document.getElementById("selected-section")!;
const elSelectedRows = document.getElementById("selected-rows")!;
const elShowReasoning = document.getElementById("show-reasoning") as HTMLInputElement;
const elSystemInput = document.getElementById("system-input") as HTMLTextAreaElement;
const elPromptInput = document.getElementById("prompt-input") as HTMLTextAreaElement;
const elStatusText = document.getElementById("status-text")!;
const elBtnRun = document.getElementById("btn-run") as HTMLButtonElement;
const elInlineBanner = document.getElementById("inline-banner")!;
const elInlinePrompt = document.getElementById("inline-prompt")!;
const elResults = document.getElementById("results")!;

function classifyModel(id: string): "gpt" | "claude" | "other" {
  const lower = id.toLowerCase();
  if (lower.includes("gpt") || lower.includes("codex") || lower.includes("o1") || lower.includes("o3") || lower.includes("o4")) {
    return "gpt";
  }
  if (lower.includes("claude") || lower.includes("opus") || lower.includes("sonnet") || lower.includes("haiku") || lower.includes("fable")) {
    return "claude";
  }
  return "other";
}

function inferProtocol(id: string): Protocol {
  if (classifyModel(id) === "claude") return "anthropic";
  return defaultProtocol;
}

function getSettingForModel(id: string): ModelSetting {
  const existing = modelSettings[id];
  if (existing) return existing;
  const inferred: ModelSetting = {
    protocol: inferProtocol(id),
    reasoning_effort: "medium",
  };
  modelSettings[id] = inferred;
  return inferred;
}

function formatTokenShort(val: number | null | undefined): string | null {
  if (!val || val <= 0) return null;
  if (val >= 1_000_000 && val % 1_000_000 === 0) return `${val / 1_000_000}M`;
  if (val >= 1000 && val % 1000 === 0) return `${val / 1000}k`;
  if (val >= 1024 && val % 1024 === 0) return `${val / 1024}K`;
  return String(val);
}

function formatLimitsLabel(info: ModelInfoItem | undefined): string {
  if (!info) return "";
  const parts: string[] = [];
  const ctx = formatTokenShort(info.context_window);
  const out = formatTokenShort(info.max_output_tokens);
  if (ctx) parts.push(`ctx ${ctx}`);
  if (out) parts.push(`max_out ${out}`);
  return parts.join(" · ");
}

function snapshotPreferences(): {
  pinned_models: string[];
  model_settings: Record<string, ModelSetting>;
} {
  const settingsCopy: Record<string, ModelSetting> = {};
  for (const [id, cfg] of Object.entries(modelSettings)) {
    settingsCopy[id] = {
      protocol: cfg.protocol,
      reasoning_effort: cfg.reasoning_effort,
      max_tokens: cfg.max_tokens ?? null,
    };
  }
  return {
    pinned_models: [...pinnedModels],
    model_settings: settingsCopy,
  };
}

async function flushPreferencesSave(): Promise<void> {
  if (prefsSaveInFlight) {
    prefsSavePending = true;
    return;
  }
  prefsSaveInFlight = true;
  let shouldRetry = false;
  try {
    do {
      prefsSavePending = false;
      const snapshot = snapshotPreferences();
      const res = await app.callServerTool({
        name: "app_save_preferences",
        arguments: snapshot,
      });
      const { errorText } = extractToolPayload(res);
      if (errorText) {
        elStatusText.textContent = `偏好設定尚未儲存：${errorText}`;
        if (prefsSavePending && prefsSaveRetries < 3) {
          shouldRetry = true;
        }
        break;
      }
      prefsSaveRetries = 0;
    } while (prefsSavePending);
  } catch (err) {
    elStatusText.textContent = `偏好設定尚未儲存：${err instanceof Error ? err.message : String(err)}`;
    if (prefsSavePending && prefsSaveRetries < 3) {
      shouldRetry = true;
    }
  } finally {
    prefsSaveInFlight = false;
    if (shouldRetry) {
      prefsSaveRetries += 1;
      prefsSavePending = false;
      if (prefsSaveTimer !== null) {
        window.clearTimeout(prefsSaveTimer);
      }
      prefsSaveTimer = window.setTimeout(() => {
        prefsSaveTimer = null;
        void flushPreferencesSave();
      }, 600 * prefsSaveRetries);
    }
  }
}

function persistPreferences(): void {
  prefsSaveRetries = 0;
  if (prefsSaveTimer !== null) {
    window.clearTimeout(prefsSaveTimer);
  }
  prefsSaveTimer = window.setTimeout(() => {
    prefsSaveTimer = null;
    void flushPreferencesSave();
  }, 300);
}

function togglePin(id: string): void {
  if (pinnedModels.includes(id)) {
    pinnedModels = pinnedModels.filter((m) => m !== id);
  } else {
    pinnedModels = [...pinnedModels, id];
  }
  if (pinnedModels.length === 0) {
    catalogExpanded = true;
  }
  renderModelPicker();
  void persistPreferences();
}

function toggleSelectModel(id: string): void {
  if (selectedModels.includes(id)) {
    selectedModels = selectedModels.filter((m) => m !== id);
  } else {
    getSettingForModel(id);
    selectedModels = [...selectedModels, id];
  }
  renderModelPicker();
  renderSelectedRows();
}

function createModelChip(id: string): HTMLElement {
  const wrap = document.createElement("div");
  wrap.className = selectedModels.includes(id) ? "model-chip-wrap selected" : "model-chip-wrap";

  const info = modelById.get(id);
  const limits = formatLimitsLabel(info);
  if (limits) wrap.title = limits;

  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "model-chip-btn";
  btn.textContent = id;
  btn.addEventListener("click", () => toggleSelectModel(id));

  const star = document.createElement("button");
  star.type = "button";
  const isPinned = pinnedModels.includes(id);
  star.className = isPinned ? "star-btn pinned" : "star-btn";
  star.textContent = isPinned ? "★" : "☆";
  star.title = isPinned ? "取消釘選" : "釘選到常用";
  star.addEventListener("click", (e) => {
    e.stopPropagation();
    togglePin(id);
  });

  wrap.append(btn, star);
  return wrap;
}

function renderModelPicker(): void {
  // Pinned bar
  const validPinned = pinnedModels.filter((id) => modelById.has(id));
  elPinnedList.innerHTML = "";
  if (validPinned.length > 0) {
    elPinnedSection.classList.remove("hidden");
    elBtnToggleCatalog.classList.remove("hidden");
    elBtnToggleCatalog.textContent = catalogExpanded ? "收合全部模型" : `展開全部 (${allModels.length})`;
    for (const id of validPinned) {
      elPinnedList.appendChild(createModelChip(id));
    }
  } else {
    elPinnedSection.classList.add("hidden");
    elBtnToggleCatalog.classList.add("hidden");
    catalogExpanded = true;
  }

  // Catalog section
  elCatalogSection.classList.toggle("hidden", !catalogExpanded);
  elModelList.innerHTML = "";
  const needle = searchQuery.trim().toLowerCase();
  const visible = allModels.filter((m) => {
    if (activeGroup !== "all" && classifyModel(m.id) !== activeGroup) return false;
    if (needle && !m.id.toLowerCase().includes(needle)) return false;
    return true;
  });

  if (visible.length === 0) {
    const empty = document.createElement("div");
    empty.className = "status-text";
    empty.textContent = allModels.length === 0 ? "尚未載入模型" : "找不到符合條件的模型";
    elModelList.appendChild(empty);
    return;
  }

  for (const m of visible) {
    elModelList.appendChild(createModelChip(m.id));
  }
}

function renderSelectedRows(): void {
  elSelectedRows.innerHTML = "";
  if (selectedModels.length === 0) {
    elSelectedSection.classList.add("hidden");
    if (!isRunning) elStatusText.textContent = "請選擇 1 個或多個模型";
    return;
  }

  elSelectedSection.classList.remove("hidden");
  for (const id of selectedModels) {
    const setting = getSettingForModel(id);
    const info = modelById.get(id);
    const limits = formatLimitsLabel(info);

    const row = document.createElement("div");
    row.className = "selected-row";

    const infoCol = document.createElement("div");
    infoCol.className = "selected-row-info";
    const nameEl = document.createElement("span");
    nameEl.className = "selected-row-name";
    nameEl.textContent = id;
    infoCol.appendChild(nameEl);

    if (limits) {
      const limEl = document.createElement("span");
      limEl.className = "selected-row-limits";
      limEl.textContent = limits;
      infoCol.appendChild(limEl);
    }

    const controls = document.createElement("div");
    controls.className = "selected-row-controls";

    const protoSelect = document.createElement("select");
    protoSelect.className = "select select-compact";
    protoSelect.title = "API 協定";
    for (const p of ["openai", "anthropic"] as const) {
      const opt = document.createElement("option");
      opt.value = p;
      opt.textContent = p;
      if (setting.protocol === p) opt.selected = true;
      protoSelect.appendChild(opt);
    }
    protoSelect.addEventListener("change", () => {
      modelSettings[id] = { ...getSettingForModel(id), protocol: protoSelect.value as Protocol };
      void persistPreferences();
    });

    const effortSelect = document.createElement("select");
    effortSelect.className = "select select-compact";
    effortSelect.title = "思考強度";
    const effortLabels: Array<[ReasoningEffort, string]> = [
      ["off", "思考: 關"],
      ["low", "思考: low"],
      ["medium", "思考: med"],
      ["high", "思考: high"],
      ["xhigh", "思考: xhigh"],
    ];
    for (const [val, label] of effortLabels) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = label;
      if (setting.reasoning_effort === val) opt.selected = true;
      effortSelect.appendChild(opt);
    }
    effortSelect.addEventListener("change", () => {
      modelSettings[id] = {
        ...getSettingForModel(id),
        reasoning_effort: effortSelect.value as ReasoningEffort,
      };
      void persistPreferences();
    });

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn-remove";
    removeBtn.textContent = "×";
    removeBtn.title = "移除";
    removeBtn.addEventListener("click", () => toggleSelectModel(id));

    controls.append(protoSelect, effortSelect, removeBtn);
    row.append(infoCol, controls);
    elSelectedRows.appendChild(row);
  }

  if (!isRunning) {
    elStatusText.textContent =
      selectedModels.length > 1
        ? `將平行查詢 ${selectedModels.length} 個模型`
        : `目標模型：${selectedModels[0]}`;
  }
}

/** Safe, lightweight DOM-based Markdown renderer (headings, lists, inline code, bold, fenced code blocks). */
function appendInlineMarkdown(parent: HTMLElement, text: string): void {
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.appendChild(code);
    } else if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.appendChild(strong);
    }
    lastIndex = match.index + token.length;
  }
  if (lastIndex < text.length) {
    parent.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

function renderMarkdown(container: HTMLElement, source: string): void {
  container.innerHTML = "";
  container.classList.add("md");

  const segments = source.split(/(```[\s\S]*?```)/g);
  for (const segment of segments) {
    if (!segment) continue;

    if (segment.startsWith("```") && segment.endsWith("```")) {
      const inner = segment.slice(3, -3);
      const nlIdx = inner.indexOf("\n");
      const lang = nlIdx >= 0 ? inner.slice(0, nlIdx).trim() : "";
      const codeText = (nlIdx >= 0 ? inner.slice(nlIdx + 1) : inner).replace(/\n$/, "");

      const box = document.createElement("div");
      box.className = "code-block";

      const bar = document.createElement("div");
      bar.className = "code-block-header";
      const langSpan = document.createElement("span");
      langSpan.textContent = lang || "code";

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "btn-copy-code";
      copyBtn.textContent = "複製程式碼";
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(codeText);
          copyBtn.textContent = "已複製 ✓";
          setTimeout(() => (copyBtn.textContent = "複製程式碼"), 1500);
        } catch {
          copyBtn.textContent = "無法複製";
        }
      });

      bar.append(langSpan, copyBtn);
      const pre = document.createElement("pre");
      const codeEl = document.createElement("code");
      codeEl.textContent = codeText;
      pre.appendChild(codeEl);
      box.append(bar, pre);
      container.appendChild(box);
      continue;
    }

    const lines = segment.split(/\r?\n/);
    let currentList: HTMLUListElement | HTMLOListElement | null = null;
    let paragraphLines: string[] = [];

    const flushParagraph = (): void => {
      if (paragraphLines.length === 0) return;
      const p = document.createElement("p");
      appendInlineMarkdown(p, paragraphLines.join("\n"));
      container.appendChild(p);
      paragraphLines = [];
    };

    const flushList = (): void => {
      currentList = null;
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        flushParagraph();
        flushList();
        continue;
      }

      const headingMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
      if (headingMatch) {
        flushParagraph();
        flushList();
        const level = headingMatch[1].length;
        const h = document.createElement(`h${level}`);
        appendInlineMarkdown(h, headingMatch[2]);
        container.appendChild(h);
        continue;
      }

      const ulMatch = /^[-*]\s+(.+)$/.exec(trimmed);
      if (ulMatch) {
        flushParagraph();
        if (!currentList || currentList.tagName !== "UL") {
          currentList = document.createElement("ul");
          container.appendChild(currentList);
        }
        const li = document.createElement("li");
        appendInlineMarkdown(li, ulMatch[1]);
        currentList.appendChild(li);
        continue;
      }

      const olMatch = /^\d+\.\s+(.+)$/.exec(trimmed);
      if (olMatch) {
        flushParagraph();
        if (!currentList || currentList.tagName !== "OL") {
          currentList = document.createElement("ol");
          container.appendChild(currentList);
        }
        const li = document.createElement("li");
        appendInlineMarkdown(li, olMatch[1]);
        currentList.appendChild(li);
        continue;
      }

      flushList();
      paragraphLines.push(line);
    }
    flushParagraph();
  }
}

function renderResults(items: QueryResultItem[]): void {
  elResults.innerHTML = "";
  if (items.length === 0) return;

  for (const item of items) {
    const card = document.createElement("article");
    card.className = item.error ? "card error" : "card";

    const header = document.createElement("div");
    header.className = "card-header";

    const title = document.createElement("div");
    title.className = "card-model";
    title.textContent = item.model;

    const meta = document.createElement("div");
    meta.className = "card-meta";
    const parts: string[] = [];
    if (item.protocol) parts.push(item.protocol);
    if (item.reasoning_effort && item.reasoning_effort !== "off") {
      parts.push(`think:${item.reasoning_effort}`);
    }
    if (typeof item.elapsed === "number") parts.push(`${item.elapsed.toFixed(1)}s`);
    if (item.usage && (item.usage.input_tokens || item.usage.output_tokens)) {
      parts.push(`${item.usage.input_tokens ?? "?"}→${item.usage.output_tokens ?? "?"} tok`);
    }
    meta.textContent = parts.join(" · ");

    header.append(title, meta);
    card.appendChild(header);

    if (item.reasoning) {
      const details = document.createElement("details");
      details.className = "reasoning-box";
      if (elShowReasoning.checked) details.open = true;
      const summary = document.createElement("summary");
      summary.textContent = "推理過程 (Reasoning)";
      const pre = document.createElement("pre");
      pre.textContent = item.reasoning;
      details.append(summary, pre);
      card.appendChild(details);
    }

    const body = document.createElement("div");
    if (item.error) {
      body.className = "card-body card-error";
      body.textContent = `Error: ${item.error}`;
    } else {
      body.className = "card-body";
      renderMarkdown(body, item.content || "(empty response)");
    }
    card.appendChild(body);

    if (!item.error && item.content) {
      const actions = document.createElement("div");
      actions.className = "card-actions";

      const btnCopy = document.createElement("button");
      btnCopy.type = "button";
      btnCopy.className = "btn";
      btnCopy.textContent = "複製";
      btnCopy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(item.content || "");
          btnCopy.textContent = "已複製 ✓";
          setTimeout(() => (btnCopy.textContent = "複製"), 1500);
        } catch {
          btnCopy.textContent = "無法複製";
        }
      });
      actions.appendChild(btnCopy);

      if (canAttachContext) {
        const btnAttach = document.createElement("button");
        btnAttach.type = "button";
        btnAttach.className = "btn";
        btnAttach.textContent = "附加到對話 Context";
        btnAttach.addEventListener("click", async () => {
          btnAttach.disabled = true;
          try {
            await app.updateModelContext({
              content: [
                {
                  type: "text",
                  text: `[CLIProxy ${item.model} 回覆]\n\n${item.content}`,
                  _meta: {
                    "com.google.antigravity/ui": {
                      label: `CLIProxy: ${item.model}`,
                    },
                  },
                },
              ],
            });
            btnAttach.textContent = "已附加 ✓";
            setTimeout(() => {
              btnAttach.textContent = "附加到對話 Context";
              btnAttach.disabled = false;
            }, 1800);
          } catch {
            btnAttach.textContent = "附加失敗";
            btnAttach.disabled = false;
          }
        });
        actions.appendChild(btnAttach);
      }

      if (canSendMessage) {
        const btnSend = document.createElement("button");
        btnSend.type = "button";
        btnSend.className = "btn";
        btnSend.textContent = "送到對話討論";
        btnSend.addEventListener("click", async () => {
          btnSend.disabled = true;
          try {
            await app.sendMessage({
              role: "user",
              content: [
                {
                  type: "text",
                  text: `以下是我從 CLIProxy (${item.model}) 取得的回覆，請幫我參考並延續處理：\n\n${item.content}`,
                },
              ],
            });
            btnSend.textContent = "已送出 ✓";
          } catch {
            btnSend.textContent = "送出失敗";
          } finally {
            setTimeout(() => {
              btnSend.textContent = "送到對話討論";
              btnSend.disabled = false;
            }, 1800);
          }
        });
        actions.appendChild(btnSend);
      }

      card.appendChild(actions);
    }

    elResults.appendChild(card);
  }
}

function setActiveTab(tab: "playground" | "image" | "monitor"): void {
  if (isInlineCompareMode) return;
  activeTab = tab;
  elTabPlayground.classList.toggle("active", tab === "playground");
  elTabImage.classList.toggle("active", tab === "image");
  elTabMonitor.classList.toggle("active", tab === "monitor");
  elPlaygroundPanel.classList.toggle("hidden", tab !== "playground");
  elResults.classList.toggle("hidden", tab !== "playground");
  elImagePanel.classList.toggle("hidden", tab !== "image");
  elMonitorPanel.classList.toggle("hidden", tab !== "monitor");
  if (tab === "monitor") {
    elBtnToggleCatalog.classList.add("hidden");
    void pollJobsNow();
  } else if (tab === "image") {
    elBtnToggleCatalog.classList.add("hidden");
    populateImageModels();
    renderImageGallery(elImgGallery, studioImages, true);
  } else {
    renderModelPicker();
  }
}

function populateImageModels(): void {
  const imageModels = allModels
    .map((m) => m.id)
    .filter((id) => id.toLowerCase().includes("image") || id.toLowerCase().includes("dall"));
  const options = imageModels.length > 0 ? imageModels : [defaultImageModel];
  const prev = elImgModelSelect.value;
  elImgModelSelect.innerHTML = "";
  for (const id of options) {
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = id;
    elImgModelSelect.appendChild(opt);
  }
  if (prev && options.includes(prev)) {
    elImgModelSelect.value = prev;
  } else if (options.includes(defaultImageModel)) {
    elImgModelSelect.value = defaultImageModel;
  }
}

function renderRefImages(): void {
  elImgRefList.innerHTML = "";
  if (refImages.length === 0) {
    elImgRefList.classList.add("hidden");
    if (!isGeneratingImage) {
      elImgStatusText.textContent = "就緒（文字生圖模式）";
      elBtnImgRun.textContent = "生成圖片";
    }
    return;
  }
  elImgRefList.classList.remove("hidden");
  for (const ref of refImages) {
    const thumb = document.createElement("div");
    thumb.className = "ref-thumb";
    thumb.title = ref.name;

    const img = document.createElement("img");
    img.src = ref.previewUrl;
    img.alt = ref.name;

    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "ref-thumb-remove";
    rm.textContent = "×";
    rm.title = "移除參考圖";
    rm.addEventListener("click", () => {
      refImages = refImages.filter((r) => r.key !== ref.key);
      renderRefImages();
    });

    thumb.append(img, rm);
    elImgRefList.appendChild(thumb);
  }
  if (!isGeneratingImage) {
    elImgStatusText.textContent = `已附 ${refImages.length} 張參考圖（改圖／風格轉換模式）`;
    elBtnImgRun.textContent = "依參考圖改圖";
  }
}

async function fetchImageDataUrl(imageId: string): Promise<string | null> {
  const cached = imageDataUrlCache.get(imageId);
  if (cached) return cached;
  try {
    const res = await app.callServerTool({
      name: "app_read_image",
      arguments: { image_id: imageId },
    });
    const { payload } = extractToolPayload(res);
    if (payload?.data_url) {
      imageDataUrlCache.set(imageId, payload.data_url);
      return payload.data_url;
    }
  } catch {
    // Ignore preview load error
  }
  return null;
}

function renderImageGallery(
  container: HTMLElement,
  images: GeneratedImageItem[],
  allowUseAsRef: boolean
): void {
  container.innerHTML = "";
  if (images.length === 0) return;

  for (const item of images) {
    const card = document.createElement("article");
    card.className = "img-card";

    const header = document.createElement("div");
    header.className = "card-header";
    const title = document.createElement("div");
    title.className = "card-model";
    title.textContent = item.model;

    const meta = document.createElement("div");
    meta.className = "card-meta";
    const bits: string[] = [];
    if (item.size) bits.push(item.size);
    if (item.quality) bits.push(item.quality);
    if (item.bytes) bits.push(`${(item.bytes / 1024).toFixed(0)} KiB`);
    if (typeof item.elapsed === "number" && item.elapsed > 0) bits.push(`${item.elapsed.toFixed(1)}s`);
    meta.textContent = bits.join(" · ");
    header.append(title, meta);
    card.appendChild(header);

    const wrap = document.createElement("div");
    wrap.className = "img-preview-wrap";
    wrap.innerHTML = `<span class="status-text">載入預覽中...</span>`;
    card.appendChild(wrap);

    void fetchImageDataUrl(item.image_id).then((dataUrl) => {
      wrap.innerHTML = "";
      if (dataUrl) {
        const img = document.createElement("img");
        img.src = dataUrl;
        img.alt = item.prompt || item.model;
        wrap.appendChild(img);
      } else {
        wrap.innerHTML = `<span class="status-text">預覽無法載入（請直接查看存檔路徑）</span>`;
      }
    });

    const pathEl = document.createElement("div");
    pathEl.className = "img-path";
    pathEl.textContent = item.path;
    card.appendChild(pathEl);

    const actions = document.createElement("div");
    actions.className = "card-actions";

    const btnCopyPath = document.createElement("button");
    btnCopyPath.type = "button";
    btnCopyPath.className = "btn";
    btnCopyPath.textContent = "複製路徑";
    btnCopyPath.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(item.path);
        btnCopyPath.textContent = "已複製 ✓";
        setTimeout(() => (btnCopyPath.textContent = "複製路徑"), 1500);
      } catch {
        btnCopyPath.textContent = "無法複製";
      }
    });
    actions.appendChild(btnCopyPath);

    if (allowUseAsRef) {
      const btnRef = document.createElement("button");
      btnRef.type = "button";
      btnRef.className = "btn";
      btnRef.textContent = "當參考圖繼續改";
      btnRef.addEventListener("click", async () => {
        const previewUrl = (await fetchImageDataUrl(item.image_id)) || "";
        const key = `id:${item.image_id}`;
        if (!refImages.some((r) => r.key === key)) {
          refImages = [
            ...refImages,
            {
              key,
              name: item.path.split(/[\\/]/).pop() || `${item.image_id}.png`,
              previewUrl,
              imageId: item.image_id,
            },
          ];
          renderRefImages();
        }
        elImgPromptInput.focus();
      });
      actions.appendChild(btnRef);
    }

    if (canAttachContext) {
      const btnAttach = document.createElement("button");
      btnAttach.type = "button";
      btnAttach.className = "btn";
      btnAttach.textContent = "附加路徑到對話";
      btnAttach.addEventListener("click", async () => {
        btnAttach.disabled = true;
        try {
          await app.updateModelContext({
            content: [
              {
                type: "text",
                text: `[CLIProxy Generated Image (${item.model})]\nPath: ${item.path}\nPrompt: ${item.prompt || ""}`,
                _meta: {
                  "com.google.antigravity/ui": {
                    label: `Image: ${item.path.split(/[\\/]/).pop() || item.image_id}`,
                  },
                },
              },
            ],
          });
          btnAttach.textContent = "已附加 ✓";
          setTimeout(() => {
            btnAttach.textContent = "附加路徑到對話";
            btnAttach.disabled = false;
          }, 1800);
        } catch {
          btnAttach.textContent = "附加失敗";
          btnAttach.disabled = false;
        }
      });
      actions.appendChild(btnAttach);
    }

    card.appendChild(actions);
    container.appendChild(card);
  }
}

async function runImageGeneration(): Promise<void> {
  const prompt = elImgPromptInput.value.trim();
  if (!prompt) {
    elImgStatusText.textContent = "請先輸入生圖或改圖描述";
    return;
  }

  isGeneratingImage = true;
  elBtnImgRun.disabled = true;
  const isEdit = refImages.length > 0;
  const model = elImgModelSelect.value || defaultImageModel;
  elImgStatusText.textContent = isEdit
    ? `正在用 ${model} 依 ${refImages.length} 張參考圖改圖...`
    : `正在用 ${model} 生成圖片...`;

  try {
    const commonArgs: Record<string, unknown> = {
      prompt,
      model,
      size: elImgSizeSelect.value,
      quality: elImgQualitySelect.value,
      background: elImgBgSelect.value,
      output_format: elImgFormatSelect.value,
      n: Number(elImgNSelect.value) || 1,
    };
    const outPath = elImgOutputPath.value.trim();
    if (outPath) commonArgs.output_path = outPath;

    let res: unknown;
    if (isEdit) {
      const refIds = refImages.filter((r) => r.imageId).map((r) => r.imageId!);
      const refDataUrls = refImages
        .filter((r) => r.dataUrl)
        .map((r) => ({ name: r.name, data_url: r.dataUrl! }));
      res = await app.callServerTool({
        name: "app_edit_image",
        arguments: {
          ...commonArgs,
          reference_image_ids: refIds,
          reference_data_urls: refDataUrls,
        },
      });
    } else {
      res = await app.callServerTool({
        name: "app_generate_image",
        arguments: commonArgs,
      });
    }

    const { payload, errorText } = extractToolPayload(res);
    if (errorText) {
      elImgStatusText.textContent = `失敗：${errorText}`;
      return;
    }

    const newImages = payload?.images || [];
    studioImages = [...newImages, ...studioImages].slice(0, 16);
    renderImageGallery(elImgGallery, studioImages, true);
    elImgStatusText.textContent = `完成！已生成 ${newImages.length} 張圖片並存檔`;
  } catch (err) {
    elImgStatusText.textContent = `發生錯誤：${err instanceof Error ? err.message : String(err)}`;
  } finally {
    isGeneratingImage = false;
    elBtnImgRun.disabled = false;
    elBtnImgRun.textContent = refImages.length > 0 ? "依參考圖改圖" : "生成圖片";
  }
}

function phaseLabel(phase: string): string {
  switch (phase) {
    case "starting":
      return "啟動中";
    case "streaming":
      return "思考 / 回覆中";
    case "exploring":
      return "蒐證查檔中";
    case "synthesizing":
      return "深度審查撰寫中";
    case "completed":
      return "已完成";
    case "failed":
      return "失敗";
    case "cancelled":
      return "已中止";
    default:
      return phase;
  }
}

function jobTypeLabel(jobType?: JobSummary["job_type"]): string {
  switch (jobType) {
    case "ask":
      return "提問";
    case "chat":
      return "對話";
    default:
      return "審查";
  }
}

function statusLabel(status: JobSummary["status"]): string {
  switch (status) {
    case "running":
      return "● 執行中";
    case "completed":
      return "✓ 完成";
    case "failed":
      return "✕ 失敗";
    case "cancelled":
      return "⊘ 已中止";
  }
}

interface ParsedTraceItem {
  kind: "read" | "search" | "list" | "diff" | "tool";
  badge: string;
  target: string;
  shortTarget: string;
}

function parseTraceEntry(raw: string): ParsedTraceItem {
  const match = /^([a-zA-Z0-9_]+)\(([\s\S]*)\)$/.exec(raw.trim());
  if (!match) {
    return { kind: "tool", badge: "tool", target: raw, shortTarget: raw };
  }
  const fn = match[1];
  const arg = match[2];
  let kind: ParsedTraceItem["kind"] = "tool";
  let badge = fn;
  if (fn === "read_file") {
    kind = "read";
    badge = "read";
  } else if (fn === "search_code") {
    kind = "search";
    badge = "search";
  } else if (fn === "list_files") {
    kind = "list";
    badge = "list";
  } else if (fn === "git_diff") {
    kind = "diff";
    badge = "diff";
  }

  let shortTarget = arg;
  if ((kind === "read" || kind === "list") && arg.length > 36) {
    const parts = arg.split("/");
    if (parts.length > 2) {
      shortTarget = `…/${parts.slice(-2).join("/")}`;
    }
  }
  return { kind, badge, target: arg, shortTarget };
}

function summarizeTraceCounts(trace: string[]): string {
  const counts: Record<string, number> = {};
  for (const raw of trace) {
    const { badge } = parseTraceEntry(raw);
    counts[badge] = (counts[badge] || 0) + 1;
  }
  return Object.entries(counts)
    .map(([k, v]) => `${k} ${v}`)
    .join(" · ");
}

function createCancelJobButton(job: JobSummary, compact: boolean): HTMLButtonElement {
  const btnCancel = document.createElement("button");
  btnCancel.type = "button";
  btnCancel.className = compact ? "btn btn-danger btn-xs" : "btn btn-danger";
  btnCancel.textContent = compact ? "中止" : "中止任務";
  btnCancel.title = "中止此背景審查任務";
  btnCancel.addEventListener("click", async (e) => {
    e.stopPropagation();
    btnCancel.disabled = true;
    btnCancel.textContent = "中止中...";
    try {
      const res = await app.callServerTool({
        name: "app_cancel_job",
        arguments: { job_id: job.job_id },
      });
      const { payload, errorText } = extractToolPayload(res);
      if (errorText) {
        elMonitorStatus.textContent = `中止失敗：${errorText}`;
        btnCancel.disabled = false;
        btnCancel.textContent = compact ? "中止" : "中止任務";
        return;
      }
      if (payload?.jobs) {
        applyJobsSnapshot(payload.jobs, payload.jobs_revision);
      }
    } catch (err) {
      elMonitorStatus.textContent = `中止失敗：${err instanceof Error ? err.message : String(err)}`;
      btnCancel.disabled = false;
      btnCancel.textContent = compact ? "中止" : "中止任務";
    }
  });
  return btnCancel;
}

function updateMonitorStatusLine(jobs: JobSummary[]): void {
  const runningCount = jobs.filter((j) => j.status === "running").length;

  if (runningCount > 0) {
    elMonitorBadge.textContent = String(runningCount);
    elMonitorBadge.classList.remove("hidden");
    elMonitorBadge.classList.add("pulsing");
    elMonitorStatus.textContent = autoRefreshJobs
      ? `執行中 ${runningCount} 個任務（每 1.5 秒自動更新）`
      : `執行中 ${runningCount} 個任務（已暫停自動更新）`;
    if (!hasAutoSwitchedToMonitor && !isInlineCompareMode) {
      hasAutoSwitchedToMonitor = true;
      setActiveTab("monitor");
    }
  } else if (jobs.length > 0) {
    elMonitorBadge.textContent = String(jobs.length);
    elMonitorBadge.classList.remove("hidden", "pulsing");
    elMonitorStatus.textContent = autoRefreshJobs
      ? `最近 ${jobs.length} 筆模型任務（新任務啟動時自動更新）`
      : `最近 ${jobs.length} 筆模型任務（已暫停自動更新）`;
  } else {
    elMonitorBadge.classList.add("hidden");
    elMonitorBadge.classList.remove("pulsing");
    elMonitorStatus.textContent = autoRefreshJobs
      ? "目前沒有進行中或最近的任務"
      : "目前沒有任務（已暫停自動更新）";
  }
}

function renderJobs(jobs: JobSummary[]): void {
  currentJobs = jobs;
  updateMonitorStatusLine(jobs);

  // Preserve outer page scroll AND every inner scrollable box so polling never jolts the viewport
  const prevWindowScrollY = window.scrollY;
  const prevScrollState = new Map<string, { atBottom: boolean; scrollTop: number }>();
  for (const el of elJobsList.querySelectorAll<HTMLElement>("[data-stream-key]")) {
    const key = el.dataset.streamKey!;
    const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    prevScrollState.set(key, {
      atBottom: distFromBottom < 36,
      scrollTop: el.scrollTop,
    });
  }

  elJobsList.innerHTML = "";
  if (jobs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent =
      "在主對話中呼叫 ask_model、chat_with_model、review_code 或 start_review_code 時，這裡會即時顯示模型思考過程、查閱的檔案與即時輸出。";
    elJobsList.appendChild(empty);
    return;
  }

  for (let idx = 0; idx < jobs.length; idx++) {
    const job = jobs[idx];
    const isCardOpen = expandedJobCards.has(job.job_id)
      ? expandedJobCards.get(job.job_id)!
      : job.status === "running" || idx === 0;

    const card = document.createElement("article");
    card.className = `job-card ${job.status}${isCardOpen ? "" : " collapsed"}`;

    const header = document.createElement("div");
    header.className = "job-header";

    const headerTop = document.createElement("div");
    headerTop.className = "job-header-top";

    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "job-collapse-btn";
    toggleBtn.setAttribute("aria-expanded", String(isCardOpen));
    toggleBtn.title = isCardOpen ? "收合任務卡片" : "展開任務卡片";

    const chevron = document.createElement("span");
    chevron.className = `chevron${isCardOpen ? " open" : ""}`;
    chevron.textContent = "▸";

    const pill = document.createElement("span");
    pill.className = `status-pill ${job.status}`;
    pill.textContent = statusLabel(job.status);

    const jobType = job.job_type || "review";
    const typePill = document.createElement("span");
    typePill.className = `job-type-pill ${jobType}`;
    typePill.textContent = jobTypeLabel(jobType);

    const modelName = document.createElement("span");
    modelName.className = "card-model";
    modelName.textContent = job.model;

    toggleBtn.append(chevron, pill, typePill, modelName);
    toggleBtn.addEventListener("click", () => {
      expandedJobCards.set(job.job_id, !isCardOpen);
      renderJobs(currentJobs);
    });

    headerTop.appendChild(toggleBtn);

    if (job.status === "running") {
      headerTop.appendChild(createCancelJobButton(job, true));
    }

    const meta = document.createElement("div");
    meta.className = "card-meta";
    const effortStr =
      job.explore_effort !== job.final_effort
        ? `${job.explore_effort}→${job.final_effort}`
        : job.final_effort;
    const isReviewJob = jobType === "review";
    const phasePart = isReviewJob
      ? `${phaseLabel(job.phase)} (${job.current_step}/${job.max_steps})`
      : phaseLabel(job.phase);
    const metaParts = [
      job.protocol,
      `think:${effortStr}`,
      phasePart,
      `${job.elapsed_seconds.toFixed(1)}s`,
    ];
    if (!isCardOpen && job.tool_trace.length > 0) {
      metaParts.push(`已查閱 ${job.tool_trace.length}`);
    }
    meta.textContent = metaParts.join(" · ");

    header.append(headerTop, meta);

    if (isReviewJob && job.status === "running" && job.max_steps > 0) {
      const pct = Math.max(4, Math.min(100, Math.round((job.current_step / job.max_steps) * 100)));
      const bar = document.createElement("div");
      bar.className = "job-progress-bar";
      const fill = document.createElement("div");
      fill.className = "job-progress-fill";
      fill.style.width = `${pct}%`;
      bar.appendChild(fill);
      header.appendChild(bar);
    }

    card.appendChild(header);

    if (!isCardOpen) {
      elJobsList.appendChild(card);
      continue;
    }

    const bodyWrap = document.createElement("div");
    bodyWrap.className = "job-body";

    const sub = document.createElement("div");
    const repoName = job.workspace_dir
      ? job.workspace_dir.split(/[\\/]/).filter(Boolean).pop() || job.workspace_dir
      : "";
    const focusPrefix = isReviewJob ? "重點" : jobType === "chat" ? "對話" : "提問";
    const fullSubText = repoName
      ? job.focus
        ? `專案：${repoName} · ${focusPrefix}：${job.focus}`
        : `專案：${repoName} · Job #${job.job_id}`
      : job.focus
        ? `${focusPrefix}：${job.focus}`
        : `Job #${job.job_id}`;
    const isLongFocus = fullSubText.length > 105;
    const isFocusOpen = expandedJobFocus.has(job.job_id);
    sub.className = isLongFocus && !isFocusOpen ? "job-sub clamped clickable" : isLongFocus ? "job-sub clickable" : "job-sub";
    sub.textContent = fullSubText;
    if (isLongFocus) {
      sub.title = isFocusOpen ? "點擊收合重點描述" : "點擊展開完整重點描述";
      sub.addEventListener("click", () => {
        if (expandedJobFocus.has(job.job_id)) {
          expandedJobFocus.delete(job.job_id);
        } else {
          expandedJobFocus.add(job.job_id);
        }
        renderJobs(currentJobs);
      });
    }
    bodyWrap.appendChild(sub);

    if (job.tool_trace.length > 0) {
      const isTraceOpen = expandedJobTraces.get(job.job_id) ?? false;
      const traceDetails = document.createElement("details");
      traceDetails.className = "collapsible-box trace-box";
      traceDetails.open = isTraceOpen;

      const traceSummary = document.createElement("summary");
      traceSummary.className = "collapsible-summary";
      traceSummary.title = summarizeTraceCounts(job.tool_trace);

      const summaryLeft = document.createElement("span");
      summaryLeft.className = "collapsible-title";
      summaryLeft.textContent = `已查閱 (${job.tool_trace.length})`;

      const latestParsed = parseTraceEntry(job.tool_trace[job.tool_trace.length - 1]);
      const latestPreview = document.createElement("span");
      latestPreview.className = "trace-latest";
      latestPreview.title = job.tool_trace[job.tool_trace.length - 1];

      const latestBadge = document.createElement("span");
      latestBadge.className = `trace-kind ${latestParsed.kind}`;
      latestBadge.textContent = latestParsed.badge;

      const latestTarget = document.createElement("span");
      latestTarget.className = "trace-latest-text";
      latestTarget.textContent = latestParsed.shortTarget;

      latestPreview.append(latestBadge, latestTarget);
      traceSummary.append(summaryLeft, latestPreview);

      const traceList = document.createElement("div");
      traceList.className = "trace-list";
      traceList.dataset.streamKey = `${job.job_id}:trace`;
      traceList.dataset.autoFollow = job.status === "running" ? "true" : "false";

      for (let tIdx = 0; tIdx < job.tool_trace.length; tIdx++) {
        const rawItem = job.tool_trace[tIdx];
        const parsed = parseTraceEntry(rawItem);
        const row = document.createElement("div");
        row.className = "trace-row";
        row.title = rawItem;

        const idxEl = document.createElement("span");
        idxEl.className = "trace-idx";
        idxEl.textContent = `#${tIdx + 1}`;

        const kindEl = document.createElement("span");
        kindEl.className = `trace-kind ${parsed.kind}`;
        kindEl.textContent = parsed.badge;

        const targetEl = document.createElement("span");
        targetEl.className = "trace-target";
        targetEl.textContent = parsed.target;

        row.append(idxEl, kindEl, targetEl);
        traceList.appendChild(row);
      }

      let prevTraceOpen = isTraceOpen;
      traceDetails.addEventListener("toggle", () => {
        const openedByUser = !prevTraceOpen && traceDetails.open;
        prevTraceOpen = traceDetails.open;
        expandedJobTraces.set(job.job_id, traceDetails.open);
        if (openedByUser && job.status === "running") {
          traceList.scrollTop = traceList.scrollHeight;
        }
      });

      traceDetails.append(traceSummary, traceList);
      bodyWrap.appendChild(traceDetails);
    }

    const detail = jobDetailCache.get(job.job_id);
    const liveReasoning = detail?.live_reasoning ?? job.live_reasoning ?? "";
    const liveContent = detail?.live_content ?? job.live_content ?? "";
    const resultText = detail?.result_text ?? job.result_text ?? null;

    if (liveReasoning) {
      const isReasoningOpen = expandedJobReasoning.has(job.job_id)
        ? expandedJobReasoning.get(job.job_id)!
        : job.status === "running";
      const details = document.createElement("details");
      details.className = "collapsible-box reasoning-box";
      details.open = isReasoningOpen;

      const summary = document.createElement("summary");
      summary.className = "collapsible-summary";
      const titleSpan = document.createElement("span");
      titleSpan.className = "collapsible-title";
      titleSpan.textContent =
        job.status === "running" ? "即時思考過程 (Streaming)" : "思考過程 (Reasoning)";
      const lenSpan = document.createElement("span");
      lenSpan.className = "collapsible-meta";
      lenSpan.textContent = `${liveReasoning.length.toLocaleString()} 字元`;
      summary.append(titleSpan, lenSpan);

      const pre = document.createElement("pre");
      pre.className = "stream-pre";
      pre.dataset.streamKey = `${job.job_id}:reasoning`;
      pre.dataset.autoFollow = job.status === "running" ? "true" : "false";
      pre.textContent = liveReasoning;

      let prevReasoningOpen = isReasoningOpen;
      details.addEventListener("toggle", () => {
        const openedByUser = !prevReasoningOpen && details.open;
        prevReasoningOpen = details.open;
        expandedJobReasoning.set(job.job_id, details.open);
        if (openedByUser && job.status === "running") {
          pre.scrollTop = pre.scrollHeight;
        }
      });

      details.append(summary, pre);
      bodyWrap.appendChild(details);
    }

    if (job.status === "failed" && job.error) {
      const errBox = document.createElement("div");
      errBox.className = "card-body card-error";
      errBox.textContent = `Error: ${job.error}`;
      bodyWrap.appendChild(errBox);
    } else if (job.status === "running" && liveContent) {
      const isStreamOpen = expandedJobStream.has(job.job_id)
        ? expandedJobStream.get(job.job_id)!
        : true;
      const details = document.createElement("details");
      details.className = "collapsible-box stream-section";
      details.open = isStreamOpen;

      const summary = document.createElement("summary");
      summary.className = "collapsible-summary";
      const lbl = document.createElement("span");
      lbl.className = "collapsible-title";
      lbl.textContent = "即時輸出 (Streaming)";
      const lenSpan = document.createElement("span");
      lenSpan.className = "collapsible-meta";
      lenSpan.textContent = `${liveContent.length.toLocaleString()} 字元`;
      summary.append(lbl, lenSpan);

      const pre = document.createElement("pre");
      pre.className = "stream-pre";
      pre.dataset.streamKey = `${job.job_id}:content`;
      pre.dataset.autoFollow = "true";
      pre.textContent = liveContent;

      let prevStreamOpen = isStreamOpen;
      details.addEventListener("toggle", () => {
        const openedByUser = !prevStreamOpen && details.open;
        prevStreamOpen = details.open;
        expandedJobStream.set(job.job_id, details.open);
        if (openedByUser) {
          pre.scrollTop = pre.scrollHeight;
        }
      });

      details.append(summary, pre);
      bodyWrap.appendChild(details);
    } else if (job.status === "completed" && (resultText || job.has_result)) {
      const details = document.createElement("details");
      details.className = "collapsible-box stream-section";
      details.open = expandedJobReports.has(job.job_id);
      const summary = document.createElement("summary");
      summary.className = "collapsible-summary";
      const lbl = document.createElement("span");
      lbl.className = "collapsible-title";
      lbl.textContent = isReviewJob ? "展開完整審查報告" : "展開完整回覆";
      summary.appendChild(lbl);

      const body = document.createElement("div");
      body.className = "card-body";
      body.dataset.streamKey = `${job.job_id}:report`;
      body.dataset.autoFollow = "false";
      if (resultText) {
        renderMarkdown(body, resultText);
      } else {
        body.textContent = "載入審查報告中...";
      }
      details.addEventListener("toggle", () => {
        if (details.open) {
          expandedJobReports.add(job.job_id);
          if (!detail?.result_text) {
            void fetchJobDetail(job.job_id).then((loaded) => {
              if (loaded?.result_text) {
                renderJobs(currentJobs);
              }
            });
          }
        } else {
          expandedJobReports.delete(job.job_id);
        }
      });
      details.append(summary, body);
      bodyWrap.appendChild(details);
    }

    const actions = document.createElement("div");
    actions.className = "card-actions";

    const copySource = job.status === "completed" ? resultText : liveContent;
    if (copySource || (job.status === "completed" && job.has_result)) {
      const btnCopy = document.createElement("button");
      btnCopy.type = "button";
      btnCopy.className = "btn";
      btnCopy.textContent = "複製報告";
      btnCopy.addEventListener("click", async () => {
        let textToCopy = copySource;
        if (!textToCopy && job.status === "completed") {
          const loaded = await fetchJobDetail(job.job_id);
          textToCopy = loaded?.result_text || "";
        }
        if (!textToCopy) return;
        try {
          await navigator.clipboard.writeText(textToCopy);
          btnCopy.textContent = "已複製 ✓";
          setTimeout(() => (btnCopy.textContent = "複製報告"), 1500);
        } catch {
          btnCopy.textContent = "無法複製";
        }
      });
      actions.appendChild(btnCopy);

      if (canAttachContext && job.status === "completed") {
        const btnAttach = document.createElement("button");
        btnAttach.type = "button";
        btnAttach.className = "btn";
        btnAttach.textContent = "附加到對話 Context";
        btnAttach.addEventListener("click", async () => {
          btnAttach.disabled = true;
          try {
            let textToAttach = resultText;
            if (!textToAttach) {
              const loaded = await fetchJobDetail(job.job_id);
              textToAttach = loaded?.result_text || "";
            }
            if (!textToAttach) {
              btnAttach.textContent = "無內容";
              btnAttach.disabled = false;
              return;
            }
            await app.updateModelContext({
              content: [
                {
                  type: "text",
                  text: `[CLIProxy Review (${job.model})]\n\n${textToAttach}`,
                  _meta: {
                    "com.google.antigravity/ui": {
                      label: `Review: ${job.model}`,
                    },
                  },
                },
              ],
            });
            btnAttach.textContent = "已附加 ✓";
            setTimeout(() => {
              btnAttach.textContent = "附加到對話 Context";
              btnAttach.disabled = false;
            }, 1800);
          } catch {
            btnAttach.textContent = "附加失敗";
            btnAttach.disabled = false;
          }
        });
        actions.appendChild(btnAttach);
      }
    }

    if (actions.childElementCount > 0) {
      bodyWrap.appendChild(actions);
    }

    card.appendChild(bodyWrap);
    elJobsList.appendChild(card);
  }

  // Restore scroll positions smoothly:
  // - Running stream boxes auto-follow bottom ONLY if user was already at bottom (or first render).
  // - Finished boxes & reports ALWAYS preserve exact scrollTop (defaulting to top 0 on first render).
  for (const el of elJobsList.querySelectorAll<HTMLElement>("[data-stream-key]")) {
    const key = el.dataset.streamKey!;
    const autoFollow = el.dataset.autoFollow === "true";
    const saved = prevScrollState.get(key);
    if (saved) {
      el.scrollTop = autoFollow && saved.atBottom ? el.scrollHeight : saved.scrollTop;
    } else if (autoFollow) {
      el.scrollTop = el.scrollHeight;
    } else {
      el.scrollTop = 0;
    }
  }
  if (Math.abs(window.scrollY - prevWindowScrollY) > 1) {
    window.scrollTo(0, prevWindowScrollY);
  }
}

function applyJobsSnapshot(jobs: JobSummary[], revision?: number): void {
  const hasRunning = jobs.some((j) => j.status === "running");
  const isUnchangedRevision = typeof revision === "number" && revision === lastJobsRevision;
  if (typeof revision === "number") {
    if (revision < lastJobsRevision) {
      return;
    }
    lastJobsRevision = revision;
  }
  // Skip redundant DOM rebuilds when nothing changed and no job is running (keeps scroll & text selection rock-solid)
  if (isUnchangedRevision && !hasRunning && currentJobs.length === jobs.length) {
    updateMonitorStatusLine(currentJobs);
    return;
  }
  const activeIds = new Set(jobs.map((j) => j.job_id));
  for (const cachedId of Array.from(jobDetailCache.keys())) {
    if (!activeIds.has(cachedId)) {
      jobDetailCache.delete(cachedId);
    }
  }
  for (const map of [expandedJobCards, expandedJobTraces, expandedJobReasoning, expandedJobStream]) {
    for (const id of Array.from(map.keys())) {
      if (!activeIds.has(id)) map.delete(id);
    }
  }
  for (const set of [expandedJobFocus, expandedJobReports]) {
    for (const id of Array.from(set.values())) {
      if (!activeIds.has(id)) set.delete(id);
    }
  }
  const nextStatuses = new Map<string, JobSummary["status"]>();
  for (const j of jobs) {
    nextStatuses.set(j.job_id, j.status);
    const prev = prevJobStatuses.get(j.job_id);
    if (prev && prev !== j.status) {
      // Invalidate stale running detail cache when a job transitions to completed/failed/cancelled
      jobDetailCache.delete(j.job_id);
    }
  }
  prevJobStatuses = nextStatuses;
  renderJobs(jobs);
}

async function fetchJobDetail(jobId: string): Promise<JobSummary | null> {
  try {
    const res = await app.callServerTool({
      name: "app_get_job",
      arguments: { job_id: jobId },
    });
    const { payload } = extractToolPayload(res);
    if (payload?.job) {
      jobDetailCache.set(jobId, payload.job);
      return payload.job;
    }
  } catch {
    // Ignore transient fetch errors
  }
  return null;
}

async function pollJobsNow(): Promise<void> {
  if (pollInFlight || isInlineCompareMode) return;
  pollInFlight = true;
  try {
    const res = await app.callServerTool({
      name: "app_list_jobs",
      arguments: {},
    });
    const { payload } = extractToolPayload(res);
    if (payload && Array.isArray(payload.jobs)) {
      const rev = payload.jobs_revision;
      if (typeof rev === "number" && rev < lastJobsRevision) {
        return;
      }
      // Fetch full live streaming buffers only for actively running jobs when on Monitor tab
      if (activeTab === "monitor") {
        const runningIds = payload.jobs
          .filter((j) => j.status === "running")
          .map((j) => j.job_id);
        await Promise.all(runningIds.map((id) => fetchJobDetail(id)));
      }
      applyJobsSnapshot(payload.jobs, rev);
    }
  } catch {
    // Ignore transient poll errors
  } finally {
    pollInFlight = false;
    scheduleNextJobPoll();
  }
}

function scheduleNextJobPoll(): void {
  if (pollTimer !== null) {
    window.clearTimeout(pollTimer);
    pollTimer = null;
  }
  if (isInlineCompareMode || !autoRefreshJobs) return;
  const hasRunning = currentJobs.some((j) => j.status === "running");
  const delayMs = hasRunning ? 1500 : activeTab === "monitor" ? 3500 : 6000;
  pollTimer = window.setTimeout(() => {
    void pollJobsNow();
  }, delayMs);
}

function setConnFormStatus(text: string, tone: "normal" | "ok" | "err" = "normal"): void {
  elConnFormStatus.textContent = text;
  elConnFormStatus.className = tone === "normal" ? "status-text" : `status-text ${tone}`;
}

function resetConnForm(): void {
  editingEndpointId = null;
  elConnFormTitle.textContent = "新增自訂端點（例如家中內網 IP）";
  elConnInputName.value = "";
  elConnInputUrl.value = "";
  elBtnConnSubmit.textContent = "新增端點";
  elBtnConnCancelEdit.classList.add("hidden");
  setConnFormStatus("API Key 沿用 mcp_config.json，不會傳到前端");
}

function startEditEndpoint(ep: EndpointProfileItem): void {
  editingEndpointId = ep.id;
  elConnFormTitle.textContent = `編輯端點：${ep.name}`;
  elConnInputName.value = ep.name;
  elConnInputUrl.value = ep.base_url;
  elBtnConnSubmit.textContent = "更新端點";
  elBtnConnCancelEdit.classList.remove("hidden");
  setConnFormStatus("修改完成後點擊「更新端點」即時套用");
  elConnInputUrl.focus();
}

function getCurrentConnectionOrDefault(): ConnectionStateData {
  return (
    connectionState || {
      env_base_url: "",
      mode: "env",
      active_endpoint_id: null,
      auto_lan_endpoint_id: null,
      endpoints: [],
      resolved: null,
    }
  );
}

function renderConnectionUI(): void {
  const conn = getCurrentConnectionOrDefault();
  const resolved = conn.resolved;

  elBtnConnection.classList.toggle("open", connectionPanelOpen);
  elConnectionPanel.classList.toggle("hidden", !connectionPanelOpen || isInlineCompareMode);

  let pillText = "預設";
  let tone: "" | "lan" | "fallback" | "error" = "";
  if (lastLoadError) {
    tone = "error";
    pillText = resolved?.label || "連線異常";
  } else if (resolved) {
    if (resolved.source === "auto_lan") {
      tone = "lan";
      pillText = "自動·內網";
    } else if (resolved.source === "auto_fallback") {
      tone = "fallback";
      pillText = "自動·外網";
    } else if (resolved.source === "manual") {
      tone = "lan";
      pillText = resolved.label || "自訂";
    } else {
      tone = "";
      pillText = "預設";
    }
  }

  elConnDot.className = tone ? `conn-dot ${tone}` : "conn-dot";
  elConnLabel.textContent = pillText;
  const tooltipParts = [resolved?.label || "預設 (ENV)"];
  if (resolved?.base_url) tooltipParts.push(resolved.base_url);
  if (typeof resolved?.latency_ms === "number") tooltipParts.push(`${resolved.latency_ms} ms`);
  if (resolved?.fallback_reason) tooltipParts.push(`內網略過：${resolved.fallback_reason}`);
  elBtnConnection.title = tooltipParts.join(" · ");

  // Active header inside panel
  elConnActiveBadge.className = tone ? `conn-state-badge ${tone}` : "conn-state-badge";
  elConnActiveBadge.textContent = resolved?.label || "預設 (ENV)";
  if (typeof resolved?.latency_ms === "number") {
    elConnActiveLatency.textContent = `${resolved.latency_ms} ms`;
    elConnActiveLatency.classList.remove("hidden");
  } else {
    elConnActiveLatency.classList.add("hidden");
  }
  elConnActiveUrl.textContent = resolved?.base_url || conn.env_base_url || "(未設定 CLIPROXY_BASE_URL)";
  if (resolved?.source === "auto_fallback" && resolved.fallback_reason) {
    elConnFallbackNote.textContent = `內網探測未通過（${resolved.fallback_reason}），已自動使用外網預設`;
    elConnFallbackNote.classList.remove("hidden");
  } else {
    elConnFallbackNote.classList.add("hidden");
  }

  // Mode pills
  for (const btn of elConnModePills.querySelectorAll<HTMLButtonElement>(".pill")) {
    btn.classList.toggle("active", btn.dataset.mode === conn.mode);
    btn.disabled = connectionSaving;
  }

  // Endpoints list
  elConnEndpointsList.innerHTML = "";

  // 1. Read-only ENV baseline row
  const envIsActive =
    !resolved || resolved.source === "env" || resolved.source === "auto_fallback";
  const envRow = document.createElement("div");
  envRow.className = envIsActive ? "conn-ep-row active" : "conn-ep-row";

  const envMain = document.createElement("div");
  envMain.className = "conn-ep-main";

  const envInfo = document.createElement("div");
  envInfo.className = "conn-ep-info";
  const envNameRow = document.createElement("div");
  envNameRow.className = "conn-ep-name-row";
  const envName = document.createElement("span");
  envName.className = "conn-ep-name";
  envName.textContent = "環境變數預設 (ENV)";
  envNameRow.appendChild(envName);
  if (envIsActive) {
    const tag = document.createElement("span");
    tag.className = "conn-ep-tag";
    tag.textContent = resolved?.source === "auto_fallback" ? "自動退回使用中" : "使用中";
    envNameRow.appendChild(tag);
  }
  const envUrlEl = document.createElement("div");
  envUrlEl.className = "conn-url";
  envUrlEl.textContent = conn.env_base_url || "(未設定)";
  envInfo.append(envNameRow, envUrlEl);

  const envActions = document.createElement("div");
  envActions.className = "conn-ep-actions";
  if (conn.mode !== "env") {
    const btnUseEnv = document.createElement("button");
    btnUseEnv.type = "button";
    btnUseEnv.className = "btn btn-xs";
    btnUseEnv.textContent = "切換使用";
    btnUseEnv.disabled = connectionSaving;
    btnUseEnv.addEventListener("click", () => {
      void saveConnectionSettings({
        mode: "env",
        endpoints: conn.endpoints,
        active_endpoint_id: conn.active_endpoint_id ?? null,
        auto_lan_endpoint_id: conn.auto_lan_endpoint_id ?? null,
      });
    });
    envActions.appendChild(btnUseEnv);
  }
  if (conn.env_base_url) {
    const btnTestEnv = document.createElement("button");
    btnTestEnv.type = "button";
    btnTestEnv.className = "btn btn-ghost btn-xs";
    btnTestEnv.textContent = "測試";
    btnTestEnv.addEventListener("click", () => {
      void testEndpointUrl(conn.env_base_url, "__env__", btnTestEnv);
    });
    envActions.appendChild(btnTestEnv);
  }
  envMain.append(envInfo, envActions);
  envRow.appendChild(envMain);

  const envTest = endpointTestResults.get("__env__");
  if (envTest) {
    const resEl = document.createElement("div");
    resEl.className = `conn-test-result ${envTest.ok ? "ok" : "err"}`;
    resEl.textContent = envTest.text;
    envRow.appendChild(resEl);
  }
  elConnEndpointsList.appendChild(envRow);

  // 2. Custom endpoints
  const effectiveAutoId =
    conn.auto_lan_endpoint_id || (conn.endpoints.length > 0 ? conn.endpoints[0].id : null);

  for (const ep of conn.endpoints) {
    const isResolved = resolved?.endpoint_id === ep.id;
    const isAutoPriority = effectiveAutoId === ep.id;

    const row = document.createElement("div");
    row.className = isResolved ? "conn-ep-row active" : "conn-ep-row";

    const main = document.createElement("div");
    main.className = "conn-ep-main";

    const info = document.createElement("div");
    info.className = "conn-ep-info";
    const nameRow = document.createElement("div");
    nameRow.className = "conn-ep-name-row";

    const nameEl = document.createElement("span");
    nameEl.className = "conn-ep-name";
    nameEl.textContent = ep.name;
    nameRow.appendChild(nameEl);

    if (isResolved) {
      const tag = document.createElement("span");
      tag.className = "conn-ep-tag";
      tag.textContent = "使用中";
      nameRow.appendChild(tag);
    }
    if (isAutoPriority) {
      const lanTag = document.createElement("span");
      lanTag.className = "conn-ep-tag lan-priority";
      lanTag.textContent = "自動優先內網";
      nameRow.appendChild(lanTag);
    }

    const urlEl = document.createElement("div");
    urlEl.className = "conn-url";
    urlEl.textContent = ep.base_url;
    info.append(nameRow, urlEl);

    const actions = document.createElement("div");
    actions.className = "conn-ep-actions";

    if (!(conn.mode === "manual" && conn.active_endpoint_id === ep.id)) {
      const btnUse = document.createElement("button");
      btnUse.type = "button";
      btnUse.className = "btn btn-xs";
      btnUse.textContent = "切換";
      btnUse.title = "手動固定使用此端點";
      btnUse.disabled = connectionSaving;
      btnUse.addEventListener("click", () => {
        void saveConnectionSettings({
          mode: "manual",
          endpoints: conn.endpoints,
          active_endpoint_id: ep.id,
          auto_lan_endpoint_id: conn.auto_lan_endpoint_id ?? ep.id,
        });
      });
      actions.appendChild(btnUse);
    }

    if (!(conn.mode === "auto" && isAutoPriority)) {
      const btnAuto = document.createElement("button");
      btnAuto.type = "button";
      btnAuto.className = "btn btn-ghost btn-xs";
      btnAuto.textContent = "設為優先";
      btnAuto.title = "啟用自動模式並優先探測此內網端點";
      btnAuto.disabled = connectionSaving;
      btnAuto.addEventListener("click", () => {
        void saveConnectionSettings({
          mode: "auto",
          endpoints: conn.endpoints,
          active_endpoint_id: conn.active_endpoint_id ?? ep.id,
          auto_lan_endpoint_id: ep.id,
        });
      });
      actions.appendChild(btnAuto);
    }

    const btnTest = document.createElement("button");
    btnTest.type = "button";
    btnTest.className = "btn btn-ghost btn-xs";
    btnTest.textContent = "測試";
    btnTest.addEventListener("click", () => {
      void testEndpointUrl(ep.base_url, ep.id, btnTest);
    });

    const btnEdit = document.createElement("button");
    btnEdit.type = "button";
    btnEdit.className = "btn btn-ghost btn-xs";
    btnEdit.textContent = "編輯";
    btnEdit.disabled = connectionSaving;
    btnEdit.addEventListener("click", () => startEditEndpoint(ep));

    const btnDel = document.createElement("button");
    btnDel.type = "button";
    btnDel.className = "btn btn-ghost btn-xs";
    btnDel.textContent = "刪除";
    btnDel.disabled = connectionSaving;
    btnDel.addEventListener("click", () => {
      const remaining = conn.endpoints.filter((item) => item.id !== ep.id);
      const nextActive =
        conn.active_endpoint_id === ep.id ? remaining[0]?.id ?? null : conn.active_endpoint_id ?? null;
      const nextAuto =
        conn.auto_lan_endpoint_id === ep.id ? remaining[0]?.id ?? null : conn.auto_lan_endpoint_id ?? null;
      const nextMode: ConnectionMode =
        remaining.length === 0 ? "env" : conn.mode;
      if (editingEndpointId === ep.id) resetConnForm();
      endpointTestResults.delete(ep.id);
      void saveConnectionSettings({
        mode: nextMode,
        endpoints: remaining,
        active_endpoint_id: nextActive,
        auto_lan_endpoint_id: nextAuto,
      });
    });

    actions.append(btnTest, btnEdit, btnDel);
    main.append(info, actions);
    row.appendChild(main);

    const epTest = endpointTestResults.get(ep.id);
    if (epTest) {
      const resEl = document.createElement("div");
      resEl.className = `conn-test-result ${epTest.ok ? "ok" : "err"}`;
      resEl.textContent = epTest.text;
      row.appendChild(resEl);
    }

    elConnEndpointsList.appendChild(row);
  }
}

async function saveConnectionSettings(next: {
  mode: ConnectionMode;
  endpoints: EndpointProfileItem[];
  active_endpoint_id: string | null;
  auto_lan_endpoint_id: string | null;
}): Promise<boolean> {
  if (connectionSaving) return false;
  connectionSaving = true;
  elBtnConnSubmit.disabled = true;
  elBtnConnReprobe.disabled = true;
  setConnFormStatus("正在套用連線設定並載入模型...");
  renderConnectionUI();
  try {
    const res = await app.callServerTool({
      name: "app_save_connection",
      arguments: next,
    });
    const { payload, errorText } = extractToolPayload(res);
    if (errorText) {
      setConnFormStatus(`儲存失敗：${errorText}`, "err");
      return false;
    }
    applyPayload(payload);
    if (payload?.error) {
      setConnFormStatus(`已切換，但讀取模型失敗：${payload.error}`, "err");
    } else {
      const resolvedLabel = payload?.connection?.resolved?.label || "已更新";
      setConnFormStatus(`已套用（${resolvedLabel}，載入 ${allModels.length} 個模型）`, "ok");
    }
    return true;
  } catch (err) {
    setConnFormStatus(
      `儲存失敗：${err instanceof Error ? err.message : String(err)}`,
      "err"
    );
    return false;
  } finally {
    connectionSaving = false;
    elBtnConnSubmit.disabled = false;
    elBtnConnReprobe.disabled = false;
    renderConnectionUI();
  }
}

async function testEndpointUrl(
  rawUrl: string,
  resultKey?: string,
  triggerBtn?: HTMLButtonElement
): Promise<void> {
  const url = rawUrl.trim();
  if (!url) {
    setConnFormStatus("請先輸入要測試的 API URL", "err");
    elConnInputUrl.focus();
    return;
  }

  const prevLabel = triggerBtn?.textContent || "";
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "測試中...";
  } else {
    setConnFormStatus("正在測試連線...");
  }

  try {
    const res = await app.callServerTool({
      name: "app_test_endpoint",
      arguments: { base_url: url },
    });
    const { payload, errorText } = extractToolPayload(res);
    if (errorText) {
      const msg = `✕ 測試失敗：${errorText}`;
      if (resultKey) {
        endpointTestResults.set(resultKey, { ok: false, text: msg });
        renderConnectionUI();
      } else {
        setConnFormStatus(msg, "err");
      }
      return;
    }
    const ok = Boolean(payload?.ok);
    const ms = typeof payload?.latency_ms === "number" ? `${payload.latency_ms} ms` : "";
    const count = typeof payload?.model_count === "number" ? `${payload.model_count} 個模型` : "";
    const msg = ok
      ? `✓ 連線成功${ms ? ` · ${ms}` : ""}${count ? ` · ${count}` : ""}`
      : `✕ ${payload?.error || "連線失敗"}`;

    if (resultKey) {
      endpointTestResults.set(resultKey, { ok, text: msg });
      renderConnectionUI();
    } else {
      if (ok && payload?.normalized_url) {
        elConnInputUrl.value = payload.normalized_url;
      }
      setConnFormStatus(msg, ok ? "ok" : "err");
    }
  } catch (err) {
    const msg = `✕ ${err instanceof Error ? err.message : String(err)}`;
    if (resultKey) {
      endpointTestResults.set(resultKey, { ok: false, text: msg });
      renderConnectionUI();
    } else {
      setConnFormStatus(msg, "err");
    }
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = prevLabel;
    }
  }
}

async function handleSubmitEndpointForm(): Promise<void> {
  const rawUrl = elConnInputUrl.value.trim();
  if (!rawUrl) {
    setConnFormStatus("請輸入 API URL（例如 http://192.168.1.50:8317/v1）", "err");
    elConnInputUrl.focus();
    return;
  }
  const rawName = elConnInputName.value.trim();
  const conn = getCurrentConnectionOrDefault();

  let nextEndpoints: EndpointProfileItem[];
  let nextAutoId = conn.auto_lan_endpoint_id ?? null;
  let nextActiveId = conn.active_endpoint_id ?? null;
  const nextMode: ConnectionMode = conn.mode;

  if (editingEndpointId) {
    nextEndpoints = conn.endpoints.map((ep) =>
      ep.id === editingEndpointId
        ? { id: ep.id, name: rawName || ep.name, base_url: rawUrl }
        : ep
    );
  } else {
    const newId = `ep-${Date.now().toString(36).slice(-6)}`;
    nextEndpoints = [
      ...conn.endpoints,
      { id: newId, name: rawName, base_url: rawUrl },
    ];
    if (!nextAutoId) nextAutoId = newId;
    if (!nextActiveId) nextActiveId = newId;
  }

  const ok = await saveConnectionSettings({
    mode: nextMode,
    endpoints: nextEndpoints,
    active_endpoint_id: nextActiveId,
    auto_lan_endpoint_id: nextAutoId,
  });
  if (ok) {
    const wasEditing = Boolean(editingEndpointId);
    const savedStatusText = elConnFormStatus.textContent || "";
    const savedStatusTone = elConnFormStatus.classList.contains("err")
      ? "err"
      : elConnFormStatus.classList.contains("ok")
        ? "ok"
        : "normal";
    resetConnForm();
    if (!wasEditing && nextMode === "env") {
      setConnFormStatus(
        "已新增端點！點上方「自動（內網優先）」或「切換」即可立即啟用",
        "ok"
      );
    } else if (savedStatusText) {
      setConnFormStatus(savedStatusText, savedStatusTone);
    }
  }
}

function applyPayload(payload: StructuredPayload | undefined): void {
  if (!payload) return;

  if (payload.mode === "compare") {
    isInlineCompareMode = true;
    elViewTabs.classList.add("hidden");
    elImagePanel.classList.add("hidden");
    elMonitorPanel.classList.add("hidden");
    elPlaygroundPanel.classList.add("hidden");
    elConnectionPanel.classList.add("hidden");
    elBtnConnection.classList.add("hidden");
    elBtnRefresh.classList.add("hidden");
    elBtnToggleCatalog.classList.add("hidden");
    elInlineBanner.classList.remove("hidden");
    elResults.classList.remove("hidden");
    elInlinePrompt.textContent = payload.prompt || "";
    const count = payload.results?.length ?? 0;
    elModelCount.textContent = `對照 ${count} 個模型`;
    renderResults(payload.results || []);
    return;
  }

  if (payload.mode === "image") {
    isInlineCompareMode = true;
    elViewTabs.classList.add("hidden");
    elImagePanel.classList.add("hidden");
    elMonitorPanel.classList.add("hidden");
    elPlaygroundPanel.classList.add("hidden");
    elConnectionPanel.classList.add("hidden");
    elBtnConnection.classList.add("hidden");
    elBtnRefresh.classList.add("hidden");
    elBtnToggleCatalog.classList.add("hidden");
    elInlineBanner.classList.remove("hidden");
    elResults.classList.remove("hidden");
    elInlinePrompt.textContent = payload.prompt || "";
    const imgs = payload.images || [];
    const label = payload.action === "edit" ? "改圖" : "生圖";
    elModelCount.textContent = `${label} · ${imgs.length} 張`;
    renderImageGallery(elResults, imgs, false);
    return;
  }

  isInlineCompareMode = false;
  elViewTabs.classList.remove("hidden");
  elBtnConnection.classList.remove("hidden");
  elBtnRefresh.classList.remove("hidden");
  elInlineBanner.classList.add("hidden");
  elPlaygroundPanel.classList.toggle("hidden", activeTab !== "playground");
  elResults.classList.toggle("hidden", activeTab !== "playground");
  elImagePanel.classList.toggle("hidden", activeTab !== "image");
  elMonitorPanel.classList.toggle("hidden", activeTab !== "monitor");

  lastLoadError = payload.error || null;
  if (payload.connection) {
    connectionState = payload.connection;
  }
  renderConnectionUI();

  if (payload.default_protocol === "anthropic" || payload.default_protocol === "openai") {
    defaultProtocol = payload.default_protocol;
  }
  if (payload.default_image_model) {
    defaultImageModel = payload.default_image_model;
  }

  if (payload.preferences) {
    pinnedModels = Array.isArray(payload.preferences.pinned_models)
      ? [...payload.preferences.pinned_models]
      : [];
    const savedSettings = payload.preferences.model_settings || {};
    const replacedSettings: Record<string, ModelSetting> = {};
    for (const [id, cfg] of Object.entries(savedSettings)) {
      replacedSettings[id] = {
        protocol: cfg.protocol === "anthropic" || cfg.protocol === "openai" ? cfg.protocol : inferProtocol(id),
        reasoning_effort: cfg.reasoning_effort || "medium",
        max_tokens: cfg.max_tokens ?? null,
      };
    }
    modelSettings = replacedSettings;
    if (pinnedModels.length > 0 && allModels.length === 0) {
      catalogExpanded = false;
    }
  }

  if (Array.isArray(payload.models)) {
    allModels = payload.models.map((item) =>
      typeof item === "string" ? { id: item } : item
    );
    modelById = new Map(allModels.map((m) => [m.id, m]));
    elModelCount.textContent = `${allModels.length} 個模型`;

    if (selectedModels.length === 0) {
      if (payload.default_model && modelById.has(payload.default_model)) {
        selectedModels = [payload.default_model];
      } else if (pinnedModels.length > 0 && modelById.has(pinnedModels[0])) {
        selectedModels = [pinnedModels[0]];
      } else if (allModels.length > 0) {
        selectedModels = [allModels[0].id];
      }
    }
    renderModelPicker();
    renderSelectedRows();
    populateImageModels();
  }

  if (Array.isArray(payload.recent_images) && payload.recent_images.length > 0 && studioImages.length === 0) {
    studioImages = payload.recent_images;
    if (activeTab === "image") {
      renderImageGallery(elImgGallery, studioImages, true);
    }
  }

  if (Array.isArray(payload.jobs)) {
    applyJobsSnapshot(payload.jobs, payload.jobs_revision);
  }

  if (payload.prompt) {
    elPromptInput.value = payload.prompt;
  }

  if (Array.isArray(payload.results) && payload.results.length > 0) {
    renderResults(payload.results);
  }

  if (payload.error) {
    elStatusText.textContent = payload.error;
  }
}

function extractToolPayload(res: unknown): { payload?: StructuredPayload; errorText?: string } {
  if (!res || typeof res !== "object") {
    return { errorText: "工具未回傳任何資料" };
  }
  const obj = res as {
    isError?: boolean;
    structuredContent?: unknown;
    content?: Array<{ type?: string; text?: string }>;
  };

  const textBlock = Array.isArray(obj.content)
    ? obj.content.find((c) => c?.type === "text" && typeof c.text === "string")?.text
    : undefined;

  if (obj.isError) {
    return { errorText: textBlock || "MCP 工具執行失敗 (isError=true)" };
  }

  if (obj.structuredContent && typeof obj.structuredContent === "object") {
    return { payload: obj.structuredContent as StructuredPayload };
  }

  if (textBlock) {
    try {
      const parsed = JSON.parse(textBlock);
      if (parsed && typeof parsed === "object") {
        return { payload: parsed as StructuredPayload };
      }
    } catch {
      return { errorText: textBlock };
    }
  }

  return { errorText: "工具回傳格式缺少 structuredContent 與 JSON content" };
}

async function refreshModels(forceProbe = false): Promise<void> {
  elBtnRefresh.disabled = true;
  elBtnConnReprobe.disabled = true;
  elStatusText.textContent = forceProbe
    ? "正在重新偵測連線並取得模型清單..."
    : "正在從 CLIProxy 取得模型清單...";
  try {
    const res = await app.callServerTool({
      name: "app_get_state",
      arguments: forceProbe ? { force_probe: true } : {},
    });
    const { payload, errorText } = extractToolPayload(res);
    if (errorText) {
      elStatusText.textContent = `更新失敗：${errorText}`;
      return;
    }
    applyPayload(payload);
    if (!payload?.error) {
      elStatusText.textContent = `已更新 ${allModels.length} 個模型`;
    }
  } catch (err) {
    elStatusText.textContent = `更新失敗：${err instanceof Error ? err.message : String(err)}`;
  } finally {
    elBtnRefresh.disabled = false;
    elBtnConnReprobe.disabled = false;
  }
}

async function runQuery(): Promise<void> {
  const prompt = elPromptInput.value.trim();
  if (!prompt) {
    elStatusText.textContent = "請先輸入提問內容";
    return;
  }
  if (selectedModels.length === 0) {
    elStatusText.textContent = "請至少選擇一個模型";
    return;
  }

  isRunning = true;
  elBtnRun.disabled = true;
  elStatusText.textContent = `正在呼叫 ${selectedModels.join(", ")}...`;
  elResults.innerHTML = `<div class="empty-state">正在等待 ${selectedModels.length} 個模型回覆...</div>`;

  try {
    const targets = selectedModels.map((id) => {
      const cfg = getSettingForModel(id);
      return {
        model: id,
        protocol: cfg.protocol,
        reasoning_effort: cfg.reasoning_effort,
        max_tokens: cfg.max_tokens ?? null,
      };
    });

    const args: Record<string, unknown> = {
      prompt,
      targets,
      include_reasoning: elShowReasoning.checked,
    };
    const systemPrompt = elSystemInput.value.trim();
    if (systemPrompt) args.system_prompt = systemPrompt;

    const res = await app.callServerTool({
      name: "app_run_models",
      arguments: args,
    });
    const { payload, errorText } = extractToolPayload(res);
    if (errorText) {
      elResults.innerHTML = "";
      const card = document.createElement("div");
      card.className = "card error";
      const body = document.createElement("div");
      body.className = "card-body card-error";
      body.textContent = errorText;
      card.appendChild(body);
      elResults.appendChild(card);
      elStatusText.textContent = "查詢發生錯誤";
      return;
    }

    const items = payload?.results || [];
    renderResults(items);
    elStatusText.textContent = `完成（${items.length} 個模型）`;
  } catch (err) {
    elResults.innerHTML = "";
    const card = document.createElement("div");
    card.className = "card error";
    const body = document.createElement("div");
    body.className = "card-body card-error";
    body.textContent = err instanceof Error ? err.message : String(err);
    card.appendChild(body);
    elResults.appendChild(card);
    elStatusText.textContent = "查詢發生錯誤";
  } finally {
    isRunning = false;
    elBtnRun.disabled = false;
  }
}

elModelSearch.addEventListener("input", () => {
  searchQuery = elModelSearch.value;
  renderModelPicker();
});

elFilterPills.addEventListener("click", (event) => {
  const target = event.target as HTMLElement;
  const group = target.dataset.group as typeof activeGroup | undefined;
  if (!group) return;
  activeGroup = group;
  for (const btn of elFilterPills.querySelectorAll(".pill")) {
    btn.classList.toggle("active", btn === target);
  }
  renderModelPicker();
});

elBtnToggleCatalog.addEventListener("click", () => {
  catalogExpanded = !catalogExpanded;
  renderModelPicker();
});

elBtnRefresh.addEventListener("click", () => {
  if (activeTab === "monitor") {
    void pollJobsNow();
  } else {
    void refreshModels(true);
  }
});

elBtnConnection.addEventListener("click", () => {
  connectionPanelOpen = !connectionPanelOpen;
  renderConnectionUI();
});

elBtnConnClose.addEventListener("click", () => {
  connectionPanelOpen = false;
  renderConnectionUI();
});

elBtnConnReprobe.addEventListener("click", () => {
  void refreshModels(true);
});

elConnModePills.addEventListener("click", (event) => {
  const btn = (event.target as HTMLElement).closest<HTMLButtonElement>(".pill");
  const mode = btn?.dataset.mode as ConnectionMode | undefined;
  if (!mode || connectionSaving) return;
  const conn = getCurrentConnectionOrDefault();
  if ((mode === "auto" || mode === "manual") && conn.endpoints.length === 0) {
    setConnFormStatus("請先在下方新增至少一個自訂端點（例如家中內網 IP）", "err");
    elConnInputUrl.focus();
    return;
  }
  if (mode === conn.mode) return;
  void saveConnectionSettings({
    mode,
    endpoints: conn.endpoints,
    active_endpoint_id: conn.active_endpoint_id ?? conn.endpoints[0]?.id ?? null,
    auto_lan_endpoint_id: conn.auto_lan_endpoint_id ?? conn.endpoints[0]?.id ?? null,
  });
});

elBtnConnTest.addEventListener("click", () => {
  void testEndpointUrl(elConnInputUrl.value, undefined, elBtnConnTest);
});

elBtnConnCancelEdit.addEventListener("click", () => {
  resetConnForm();
});

elBtnConnSubmit.addEventListener("click", () => {
  void handleSubmitEndpointForm();
});

elConnInputUrl.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    void handleSubmitEndpointForm();
  }
});

elBtnRefreshJobs.addEventListener("click", () => {
  void pollJobsNow();
});

elMonitorAutoRefresh.addEventListener("change", () => {
  autoRefreshJobs = elMonitorAutoRefresh.checked;
  updateMonitorStatusLine(currentJobs);
  if (autoRefreshJobs) {
    void pollJobsNow();
  } else if (pollTimer !== null) {
    window.clearTimeout(pollTimer);
    pollTimer = null;
  }
});

elViewTabs.addEventListener("click", (event) => {
  const btn = (event.target as HTMLElement).closest<HTMLButtonElement>(".view-tab");
  const tab = btn?.dataset.tab as "playground" | "image" | "monitor" | undefined;
  if (tab) setActiveTab(tab);
});

elImgRefInput.addEventListener("change", () => {
  const files = elImgRefInput.files;
  if (!files || files.length === 0) return;
  for (const file of Array.from(files)) {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== "string") return;
      refImages = [
        ...refImages,
        {
          key: `file:${file.name}:${Date.now()}:${Math.random()}`,
          name: file.name,
          previewUrl: reader.result,
          dataUrl: reader.result,
        },
      ];
      renderRefImages();
    };
    reader.readAsDataURL(file);
  }
  elImgRefInput.value = "";
});

elBtnImgRun.addEventListener("click", () => {
  void runImageGeneration();
});

elImgPromptInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    void runImageGeneration();
  }
});

elBtnRun.addEventListener("click", () => {
  void runQuery();
});

elPromptInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    void runQuery();
  }
});

// Register handlers BEFORE connect() so no initial notification is missed.
app.ontoolinput = ({ arguments: args }) => {
  if (args && typeof args === "object" && "prompt" in args && typeof args.prompt === "string") {
    elInlinePrompt.textContent = args.prompt;
  }
};

app.ontoolresult = (result) => {
  applyPayload(result.structuredContent as StructuredPayload | undefined);
};

app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

async function init(): Promise<void> {
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);

  const caps = app.getHostCapabilities();
  canAttachContext = Boolean(caps?.updateModelContext);
  canSendMessage = Boolean(caps?.message);

  if (allModels.length === 0 && !isInlineCompareMode) {
    await refreshModels();
  }
  if (!isInlineCompareMode) {
    scheduleNextJobPoll();
  }
}

void init();
