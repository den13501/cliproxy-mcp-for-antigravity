# 工具群組與 Profiles 設計提案

**尚未實作。** 目前設定請見 [README](../README.md)。Profile 是啟動時的工具組合，不是模型名稱，也不是安全沙盒。

## 模組邊界

| 模組 | 現有入口 | 需要額外檢查的操作 |
|---|---|---|
| Core | `list_models` | 僅列出獲准模型；列出不代表能生圖 |
| Chat | `ask_model`、`chat_with_model`、`compare_models` | 附加本機檔案、外送內容、平行請求 |
| Images | `generate_image`、`edit_image` | 參考圖與遮罩讀取、遠端下載、輸出與覆寫 |
| Review | `review_code`、`start_review_code`、`get_review_result` | Git diff、工作區讀取、任務歸屬及取消 |
| Playground | `open_playground` 與 App 內部工具 | 僅提供已授權模組的 UI，不授予新的能力 |

## 預設組合

每個選項均含 Core。未設定 Profile 且無其他覆蓋時使用 `full`，讓既有 Antigravity 設定繼續運作。

| `CLIPROXY_PROFILE` | Chat | Images | Review | Playground |
|---|:---:|:---:|:---:|:---:|
| `full` | ✓ | ✓ | ✓ | ✓ |
| `minimal` | — | — | — | — |
| `image` | — | ✓ | — | — |
| `developer` | ✓ | — | ✓ | — |
| `reviewer` | — | — | ✓ | — |
| `assistant` | ✓ | — | — | — |
| `custom` | 按開關 | 按開關 | 按開關 | 按開關 |

`custom` 未指定的模組預設關閉。先用組合覆蓋常見需求，不為每種排列新增名稱。

### 範例：Cline 開發兼生圖

```dotenv
CLIPROXY_PROFILE=developer
CLIPROXY_ENABLE_IMAGES=true
CLIPROXY_ENABLE_PLAYGROUND=false
```

### 範例：只提供文字生圖

```dotenv
CLIPROXY_PROFILE=image
CLIPROXY_DISABLED_TOOLS=edit_image
```

預期只列出 `list_models`、`generate_image`。輸出根目錄另行限制，不能由提示詞指定任意磁碟位置。

## 啟動與執行規則

1. 解析 Profile，再依 `CLIPROXY_ENABLE_CHAT`、`CLIPROXY_ENABLE_IMAGES`、`CLIPROXY_ENABLE_REVIEW`、`CLIPROXY_ENABLE_PLAYGROUND` 覆蓋。未知 Profile、無效布林或拼錯的工具名須明確報錯，不回退至完整模式。
2. 套用工具禁止清單，移除依賴已停用能力的 App 入口。關閉 Playground 時不註冊其資源，也不在標準工具留下無效的 UI 連結。
3. 註冊工具並固定本次程序的能力上限。第一版修改設定須重啟；不依賴客戶端即時更新工具清單。
4. 每次操作再次檢查模型、路徑、外送與資源限制。禁止規則優先；背景任務沿用建立時的授權，不可藉由 App 或其他實例讀取結果。

## 驗證案例

- `full`：比較改造前後的公開工具名稱、參數、摘要與 App 資源。
- `image`：不提供程式碼讀取工具；直接要求執行 `review_code` 必須失敗且不發送請求。
- `image` 加禁用改圖：即使開啟 Playground，也不得透過 `app_edit_image` 提交參考圖。
- `assistant`：不允許工作區讀取時，`ask_model` 的 `file_paths` 不可繞過限制。
- 同時開兩個實例：使用不同輸出目錄與權限；任一實例均不能讀取另一實例的私有資料。

多實例適合分開憑證、權限與逾時；若只是想減少工具數量，優先選單一精簡 Profile。工具定義是否節省 Token，須依客戶端實際送出的請求量測。