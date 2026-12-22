# CLIProxy MCP 雙機協作規範

先讀 [README](README.md) 確認現況，再看 [ROADMAP](ROADMAP.md) 與[實測紀錄](docs/compatibility.md)。規劃中的環境變數不可當成已支援功能。若客戶端不自動載入本文件，請在開始工作時明確要求 Agent 閱讀。

## 兩台電腦怎麼接手

1. 開工先看 `git status -sb`、`git remote -v` 與 `git log -1 --oneline`。工作區有未提交變更時先確認所有權，不強制重設。
2. 執行 `git fetch origin`。新工作從 `origin/main` 建立 `feature/`、`fix/` 或 `docs/` 分支；接手既有工作則追蹤同名遠端分支。避免兩台同時改動同一分支。
3. 分開提交文件、重構與行為變更。依維護者授權推送工作分支，以 PR 記錄範圍、測試結果、未驗證項目及下一步。只有本機 commit 不會同步到另一台電腦。
4. 合併前交叉驗證 Cline 與 Antigravity。切回乾淨的 `main` 後以 `git pull --ff-only` 同步，不覆寫分歧歷史。

## 開發與驗收

- 使用 Python ≥ 3.10、uv 與已提交的鎖檔。每台電腦各自建立虛擬環境。非依賴更新不重寫鎖檔。
- 保留兩個 CLI 名稱及既有工具參數。標準工具不得依賴特定客戶端的面板。stdio 的 stdout 僅傳送協定訊息；診斷寫 stderr 並遮蔽敏感資訊。
- 行為變更補回歸測試，執行 `uv run --frozen --extra dev pytest`。文件變更檢查相對連結與 `git diff --check`。未跑的測試明確標出。
- 模型請求預設模擬。涉及費用、上傳檔案或外送程式碼前先取得授權。不要提交私人 FQDN、憑證、生成圖片、審查內容或個人工作區設定。
- 通用化時沿用單一 Python 實作。新增工具需說明所屬模組、讀寫範圍及沒有 UI 時的回傳方式，並對照 [Profiles 提案](docs/profiles.md) 檢查間接入口。