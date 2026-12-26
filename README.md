# cliproxy-mcp-for-antigravity

一個輕量的 **MCP (Model Context Protocol) Server**，讓你可以在 **Google Antigravity**（或其他支援 MCP 的客戶端）中靈活調用自己架設的 **CLIProxy** 上的各種模型（支援 OpenAI `/v1/chat/completions` 與 Anthropic `/v1/messages` 格式）。

## 提供的工具（Tools）與互動介面（MCP App）

- `list_models(filter?)`：列出 CLIProxy 上可用的模型清單，支援關鍵字篩選（例如 `"astra"`、`"claude"`）。
- `ask_model(prompt, model?, ..., workspace_dir?, file_paths?)`：向指定模型發送單輪提問；可選擇直接傳入 `workspace_dir` + `file_paths` 由 MCP Server 本機讀檔，省下主代理搬運程式碼的 Token。
- `review_code(workspace_dir, focus?, model?, file_paths?, include_git_diff?, staged_only?, git_ref?, max_steps?, reasoning_effort?, explore_reasoning_effort?, time_budget_seconds?, ...)`：**同步唯讀 Agentic 程式碼審查**。
  - 自動讀取 `git status`、`git diff` 與指定檔案，提供唯讀沙盒工具（`list_files`、`read_file`、`search_code`、`git_diff`）讓遠端模型主動查證。
  - **內建混合思考（Split-Effort）與軟時間預算（預設 135s）**：當 `reasoning_effort` 為 `high` / `xhigh` 且 `explore_reasoning_effort="auto"` 時，查檔階段自動以 `low` 快速蒐證，最後一輪切回 `high` / `xhigh` 深度審查，穩定在 Antigravity 3 分鐘 MCP 逾時上限內產出高品質報告。
- `start_review_code(...)` + `get_review_result(job_id, wait_seconds=90, cancel=False)`：**背景長時深度審查模式（徹底突破 3 分鐘逾時上限）**。適合超大型專案（如大型 C++ 庫）或全程 `high` / `xhigh` 搭配 8 輪以上深度巡檢，背景執行並分段回報進度與最終報告。
- `chat_with_model(messages, ...)`：向指定模型發送多輪對話。
- `compare_models(prompt, models, ...)`：平行同時詢問多個模型，並在對話中渲染互動式並排對照卡片。
- `generate_image(prompt, model?, size?, quality?, background?, output_format?, n?, output_path?)`：**文字生圖**（支援 `gpt-image-2.6` 等模型），支援透明去背與自訂存檔路徑，並在對話中內嵌圖片預覽卡片。
- `edit_image(prompt, image_paths, mask_path?, model?, size?, quality?, background?, output_format?, input_fidelity?, n?, output_path?)`：**參考圖改圖／風格轉換**。可傳入 1 張或多張本機參考圖（及選配遮罩），讓模型依參考圖改背景、融合素材或維持風格再創作。
- `open_playground(prompt?)`：**CLIProxy 互動工作台（MCP App）**，出現在 Antigravity 的**右側面板 `+` 選單**中：
  - **連線端點切換（Header `⚙` 膠囊）**：支援免重啟熱切換多個 CLIProxy 位址（例如家中內網 IP 與外網預設），內建 **自動內網優先（Auto Fallback）** 模式（短逾時探測內網、連不上自動退回環境變數外網位址並快取結果）與一鍵測試連線延遲；API Key 僅保留在 `mcp_config.json` 不傳到前端
  - **生圖分頁（Image Studio）**：直接挑選生圖模型、尺寸／畫質／透明去背，支援上傳多張參考圖改圖，也支援一鍵將剛生成的圖片設為參考圖連續迭代！
  - **即時監控分頁（Live Monitor）**：當主對話執行 `ask_model`、`chat_with_model`、`review_code` 或 `start_review_code` 時，即時顯示任務進度、目前階段（思考 / 回覆中、蒐證查檔中、深度審查撰寫中）、**可折疊的已查閱檔案軌跡（含最新動作預覽）**、**SSE 即時串流思考過程與輸出片段**，並支援從標題列一鍵中止執行中的任務
  - **Playground 分頁**：支援星號釘選常用模型、摺疊全部清單、搜尋與分類篩選
  - **每個已選模型各自獨立設定協定（`openai` / `anthropic`）與思考強度（`off / low / medium / high / xhigh`，預設 `medium`）**，自動記憶於本機 `~/.gemini/config/cliproxy_prefs.json`
  - 自動偵測 CLIProxy 回報的 `context_window` 與 `max_output_tokens` 並顯示每次回覆的實際 token 用量
  - 回覆支援 Markdown 排版、程式碼區塊一鍵複製、推理過程折疊，以及一鍵附加到對話 Context 或送到對話討論

## 環境變數

| 變數名稱 | 必填 | 預設值 | 說明 |
| :--- | :---: | :--- | :--- |
| `CLIPROXY_BASE_URL` | ✅ | - | CLIProxy 位址（結尾有沒有 `/v1` 都會自動正規化，例如 `http://localhost:8317/v1`） |
| `CLIPROXY_API_KEY` | ❌ | `""` | API Key / Bearer Token（若本機免驗證可留空） |
| `CLIPROXY_DEFAULT_MODEL` | ❌ | `""` | 未指定 `model` 時的預設文字模型（例如 `gpt-6.3-astra`） |
| `CLIPROXY_DEFAULT_IMAGE_MODEL` | ❌ | `gpt-image-2.6` | 未指定 `model` 時的預設生圖模型 |
| `CLIPROXY_IMAGE_DIR` | ❌ | `~/.gemini/config/cliproxy_images` | 未指定 `output_path` 時的預設圖片存檔資料夾 |
| `CLIPROXY_PROTOCOL` | ❌ | `openai` | 預設協定：`openai` 或 `anthropic`（單次呼叫時仍可用 `protocol` 參數覆蓋） |
| `CLIPROXY_TIMEOUT` | ❌ | `180` | 請求逾時秒數（推理模型建議設 180 秒以上） |
| `CLIPROXY_STREAM` | ❌ | `true` | 是否啟用 SSE 串流接收審查思考過程與輸出（設為 `false` 可切回非串流模式） |
| `CLIPROXY_LAN_PROBE_TIMEOUT` | ❌ | `1.2` | 自動內網優先模式下探測內網端點的逾時秒數（上限 10 秒） |
| `CLIPROXY_ALLOWED_WORKSPACE_ROOTS` | ❌ | `""` | 選配安全邊界：以系統路徑分隔符（Windows `;`、macOS/Linux `:`）列出允許 `review_code` 與圖片讀寫的根目錄 |
| `CLIPROXY_ALLOWED_IMAGE_HOSTS` | ❌ | `""` | 選配：當上游以外部 URL 回傳圖片時，允許下載的額外主機名稱（逗號分隔；預設僅信任 CLIProxy 本身主機） |
| `CLIPROXY_MAX_RUNNING_REVIEWS` | ❌ | `3` | 同時執行中的程式碼審查任務上限 |

## 在 Antigravity 中設定

編輯 Antigravity 全域設定檔 `~/.gemini/config/mcp_config.json`（Windows 為 `C:\Users\<你的使用者名稱>\.gemini\config\mcp_config.json`）。

### 方式 A：使用本機 Repo（開發／本機使用）

```json
{
  "mcpServers": {
    "cliproxy": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "D:/github_project/cliproxy-mcp-for-antigravity",
        "cliproxy-mcp-for-antigravity"
      ],
      "env": {
        "CLIPROXY_BASE_URL": "http://localhost:8317/v1",
        "CLIPROXY_API_KEY": "your-api-key",
        "CLIPROXY_DEFAULT_MODEL": "gpt-6.3-astra"
      }
    }
  }
}
```

### 方式 B：從 GitHub 直接執行（免 clone，適合其他電腦）

其他電腦只要有安裝 `uv`，直接在 `mcp_config.json` 填入：

```json
{
  "mcpServers": {
    "cliproxy": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/den13501/cliproxy-mcp-for-antigravity",
        "cliproxy-mcp-for-antigravity"
      ],
      "env": {
        "CLIPROXY_BASE_URL": "https://your-cliproxy.example.com/v1",
        "CLIPROXY_API_KEY": "your-api-key",
        "CLIPROXY_DEFAULT_MODEL": "gpt-6.3-astra"
      }
    }
  }
}
```

> 儲存 `mcp_config.json` 後，在 Antigravity 中重新載入或前往 **Additional Options (`...`) > MCP Servers** 即可確認 `cliproxy` 是否已連線。

## 開發與測試

```bash
uv run --extra dev pytest
```
