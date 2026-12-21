import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

interface QueryResultItem {
  model: string;
  protocol?: string;
  elapsed?: number;
  content?: string;
  reasoning?: string | null;
  error?: string | null;
}

interface StructuredPayload {
  mode?: "playground" | "compare";
  models?: string[];
  default_model?: string;
  default_protocol?: string;
  prompt?: string;
  results?: QueryResultItem[];
  error?: string;
}

const app = new App({ name: "CLIProxy Playground", version: "0.1.0" }, {});

let allModels: string[] = [];
let selectedModels: string[] = [];
let activeGroup: "all" | "gpt" | "claude" | "other" = "all";
let searchQuery = "";
let isRunning = false;
let canAttachContext = false;
let canSendMessage = false;

const elModelCount = document.getElementById("model-count")!;
const elPlaygroundPanel = document.getElementById("playground-panel")!;
const elInlineBanner = document.getElementById("inline-banner")!;
const elInlinePrompt = document.getElementById("inline-prompt")!;
const elModelSearch = document.getElementById("model-search") as HTMLInputElement;
const elFilterPills = document.getElementById("filter-pills")!;
const elSelectedBar = document.getElementById("selected-bar")!;
const elModelList = document.getElementById("model-list")!;
const elReasoningSelect = document.getElementById("reasoning-select") as HTMLSelectElement;
const elProtocolSelect = document.getElementById("protocol-select") as HTMLSelectElement;
const elShowReasoning = document.getElementById("show-reasoning") as HTMLInputElement;
const elSystemInput = document.getElementById("system-input") as HTMLTextAreaElement;
const elPromptInput = document.getElementById("prompt-input") as HTMLTextAreaElement;
const elStatusText = document.getElementById("status-text")!;
const elBtnRun = document.getElementById("btn-run") as HTMLButtonElement;
const elBtnRefresh = document.getElementById("btn-refresh") as HTMLButtonElement;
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

function renderSelectedBar(): void {
  elSelectedBar.innerHTML = "";
  if (selectedModels.length === 0) {
    elSelectedBar.classList.add("hidden");
    elStatusText.textContent = "請選擇 1 個或多個模型";
    return;
  }
  elSelectedBar.classList.remove("hidden");
  const label = document.createElement("span");
  label.textContent = `已選 (${selectedModels.length})：`;
  elSelectedBar.appendChild(label);

  for (const id of selectedModels) {
    const tag = document.createElement("button");
    tag.type = "button";
    tag.className = "selected-tag";
    tag.textContent = `${id} ×`;
    tag.addEventListener("click", () => toggleModel(id));
    elSelectedBar.appendChild(tag);
  }
  if (!isRunning) {
    elStatusText.textContent =
      selectedModels.length > 1
        ? `將平行查詢 ${selectedModels.length} 個模型`
        : `目標模型：${selectedModels[0]}`;
  }
}

function toggleModel(id: string): void {
  if (selectedModels.includes(id)) {
    selectedModels = selectedModels.filter((m) => m !== id);
  } else {
    selectedModels = [...selectedModels, id];
  }
  renderSelectedBar();
  renderModelList();
}

function renderModelList(): void {
  elModelList.innerHTML = "";
  const needle = searchQuery.trim().toLowerCase();
  const visible = allModels.filter((id) => {
    if (activeGroup !== "all" && classifyModel(id) !== activeGroup) return false;
    if (needle && !id.toLowerCase().includes(needle)) return false;
    return true;
  });

  if (visible.length === 0) {
    const empty = document.createElement("div");
    empty.className = "status-text";
    empty.textContent = allModels.length === 0 ? "尚未載入模型" : "找不到符合條件的模型";
    elModelList.appendChild(empty);
    return;
  }

  for (const id of visible) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = selectedModels.includes(id) ? "model-chip selected" : "model-chip";
    btn.textContent = id;
    btn.addEventListener("click", () => toggleModel(id));
    elModelList.appendChild(btn);
  }
}

function renderResults(items: QueryResultItem[]): void {
  elResults.innerHTML = "";
  if (items.length === 0) {
    return;
  }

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
    if (typeof item.elapsed === "number") parts.push(`${item.elapsed.toFixed(1)}s`);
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
    body.className = item.error ? "card-body card-error" : "card-body";
    body.textContent = item.error ? `Error: ${item.error}` : item.content || "(empty response)";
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

function applyPayload(payload: StructuredPayload | undefined): void {
  if (!payload) return;

  if (payload.mode === "compare") {
    elPlaygroundPanel.classList.add("hidden");
    elBtnRefresh.classList.add("hidden");
    elInlineBanner.classList.remove("hidden");
    elInlinePrompt.textContent = payload.prompt || "";
    const count = payload.results?.length ?? 0;
    elModelCount.textContent = `對照 ${count} 個模型`;
    renderResults(payload.results || []);
    return;
  }

  elPlaygroundPanel.classList.remove("hidden");
  elBtnRefresh.classList.remove("hidden");
  elInlineBanner.classList.add("hidden");

  if (Array.isArray(payload.models)) {
    allModels = payload.models;
    elModelCount.textContent = `${allModels.length} 個模型`;
    if (selectedModels.length === 0) {
      if (payload.default_model && allModels.includes(payload.default_model)) {
        selectedModels = [payload.default_model];
      } else if (allModels.length > 0) {
        selectedModels = [allModels[0]];
      }
    }
    renderSelectedBar();
    renderModelList();
  }

  if (payload.default_protocol && ["auto", "openai", "anthropic"].includes(payload.default_protocol)) {
    elProtocolSelect.value = payload.default_protocol;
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

async function refreshModels(): Promise<void> {
  elBtnRefresh.disabled = true;
  elStatusText.textContent = "正在從 CLIProxy 取得模型清單...";
  try {
    const res = await app.callServerTool({
      name: "app_get_state",
      arguments: {},
    });
    applyPayload(res.structuredContent as StructuredPayload | undefined);
    elStatusText.textContent = `已更新 ${allModels.length} 個模型`;
  } catch (err) {
    elStatusText.textContent = `更新失敗：${err instanceof Error ? err.message : String(err)}`;
  } finally {
    elBtnRefresh.disabled = false;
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
    const args: Record<string, unknown> = {
      prompt,
      models: selectedModels,
      protocol: elProtocolSelect.value,
      include_reasoning: elShowReasoning.checked,
    };
    const systemPrompt = elSystemInput.value.trim();
    if (systemPrompt) args.system_prompt = systemPrompt;
    if (elReasoningSelect.value) args.reasoning_effort = elReasoningSelect.value;

    const res = await app.callServerTool({
      name: "app_run_models",
      arguments: args,
    });
    const payload = res.structuredContent as StructuredPayload | undefined;
    renderResults(payload?.results || []);
    elStatusText.textContent = `完成（${payload?.results?.length ?? 0} 個模型）`;
  } catch (err) {
    elResults.innerHTML = `<div class="card error"><div class="card-body card-error">${err instanceof Error ? err.message : String(err)}</div></div>`;
    elStatusText.textContent = "查詢發生錯誤";
  } finally {
    isRunning = false;
    elBtnRun.disabled = false;
  }
}

elModelSearch.addEventListener("input", () => {
  searchQuery = elModelSearch.value;
  renderModelList();
});

elFilterPills.addEventListener("click", (event) => {
  const target = event.target as HTMLElement;
  const group = target.dataset.group as typeof activeGroup | undefined;
  if (!group) return;
  activeGroup = group;
  for (const btn of elFilterPills.querySelectorAll(".pill")) {
    btn.classList.toggle("active", btn === target);
  }
  renderModelList();
});

elBtnRefresh.addEventListener("click", () => {
  void refreshModels();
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

  // If opened without initial models yet, fetch them eagerly.
  if (allModels.length === 0 && !elPlaygroundPanel.classList.contains("hidden")) {
    await refreshModels();
  }
}

void init();
