# 跨客戶端驗證紀錄

基準：`d03e40a`。靜態檢查確認 Server 使用 stdio，Cline 4.1.30 包含 stdio 與 MCP Apps 相關程式碼；不代表端到端測試通過。使用者曾在另一台電腦以 Antigravity 成功生圖，當時版本未記錄。

| 驗證項目 | Antigravity | Cline 4.1.30 |
|---|---|---|
| 初始化、工具清單、模型篩選 | 待重測 | 待測 |
| 文字生圖及本機存檔 | 曾成功，待同版重測 | 待測 |
| 參考圖、遮罩與拒絕覆寫 | 待測 | 待測 |
| 對話、比較與唯讀審查 | 待測 | 待測 |
| 背景任務查詢與取消 | 待測 | 待測 |
| 圖片卡片、Image Studio、Live Monitor | 待測 | 待測 |
| Antigravity 專屬右側面板 | 待測 | 不適用 |

## 重現流程

1. 兩台電腦使用相同 commit，以 `uv run --frozen --extra dev pytest` 驗證既有測試。記錄版本與失敗項目。
2. 以本機 `uv` 啟動，參數依序為 `run`、`--frozen`、`--directory`、本機 Repo 絕對路徑、`cliproxy-mcp`。透過客戶端私有環境設定傳入 `CLIPROXY_BASE_URL` 與必要的 `CLIPROXY_API_KEY`，不要假設自動讀取 `.env`。
3. 將 `CLIPROXY_IMAGE_DIR` 與 `CLIPROXY_ALLOWED_WORKSPACE_ROOTS` 指向同一個空白測試目錄。先關閉自動核准。生圖可先試 `CLIPROXY_TIMEOUT=300`，Cline 的 `timeout` 設為 360 秒，依實際限制調整。
4. 確認 `initialize` 與 `tools/list`，再呼叫 `list_models` 篩選 `gpt-image`。模型清單不能取代生圖驗證。
5. 經同意後只生成一張測試圖，記錄模型、耗時、摘要與檔案可讀性。逾時先確認是否已存檔或計費，不自動重送。覆寫與錯誤路徑優先用模擬回應測試。
6. 分開記錄文字結果與 App 渲染。無預覽但檔案可讀，應記為工具成功、介面待排查。審查工具僅用無敏感資料的測試專案。

新增實測紀錄時列出日期、commit、OS、Python／uv／SDK、客戶端版本、測項、結果與去識別化錯誤。不要附上私人網址、密鑰或完整請求。