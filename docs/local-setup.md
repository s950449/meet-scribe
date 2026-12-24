# 本機執行（Linux / Intel Arc B390，LocalAI SYCL）

## 環境位置

- Python 3.12 虛擬環境：專案下的 `.venv/`
- 設定：`~/.config/meetscribe/config.toml`
- 模型：`~/.local/share/meetscribe/models/`
  - `ggml-breeze-asr-25.bin`（Breeze-ASR-25 轉成的 GGML f16，3.1 GB）
  - `gemma-4-12b-it-UD-Q4_K_XL.gguf`（7.37 GB）
- 測試輸入：`~/.local/share/meetscribe/smoke-test/`

ASR 和 LLM 都由 LocalAI 的 Intel image（`localai/localai:v4.11.0-gpu-intel`，
以 digest 固定，oneAPI 2025.3）在 SYCL / Level Zero 上服務：

| 模型 ID | LocalAI backend | 用途 |
| --- | --- | --- |
| `breeze-asr-25` | `intel-sycl-f16-whisper` | 逐字稿（`/v1/audio/transcriptions`） |
| `gemma-4-12b-it` | `intel-sycl-f16-llama-cpp` | 潤飾、摘要（`/v1/chat/completions`） |

meetscribe 用 `openai-api` ASR backend 和 `llama-server` LLM provider
連到同一個 `127.0.0.1:8080`。處理音訊只走本機 loopback，不需要 API key。
說話者依麥克風／系統雙軌區分，不是聲紋辨識。

## 潤飾和摘要改用雲端 API

本機 Gemma 4 12B 潤稿一場 10 分鐘的會議要 20 分鐘以上（見下方效能紀錄），所以潤飾和摘要
改用 OpenAI 相容的雲端 API。**逐字稿文字會送到該供應商**；音訊和 ASR 仍只在本機。

```toml
[llm]
provider = "openai-compatible"
base_url = "https://<provider>/v1"
model = "<model id>"
api_key_env = "LLM_API_KEY"   # 金鑰只放環境變數，見下方「Token 與金鑰」
context_tokens = 16384        # 每批約 6.5k token 輸入、相近長度輸出
timeout = 300
```

使用雲端 provider 時，只會送出 config 有明確設定的 `temperature` / `top_p`；
`top_k`、`min_p`、`chat_template_kwargs` 只送給本機 server。遇到 429 或 5xx 會重試 2 次。
模型一律依 config 指定，不會從 `/v1/models` 自動挑。這時 LocalAI 只需要服務 Breeze；
Gemma 不會被載入，模型檔可以保留，當作離線時的備援。

## 啟動

先把模型檔放到 `~/.local/share/meetscribe/models/`，目錄不存在時腳本不會啟動：

```bash
mkdir -p ~/.local/share/meetscribe/models
```

- `ggml-breeze-asr-25.bin`：依下方「重新轉換 Breeze-ASR-25」產生。
- `gemma-4-12b-it-UD-Q4_K_XL.gguf`：只有用本機 LLM 潤飾時才需要，從 Hugging Face 的
  `unsloth/gemma-4-12b-it-GGUF` 下載。缺少時腳本會提醒，但仍會啟動。

接著安裝 backend（只需一次，約 600 MB；本機還沒有 LocalAI image 時，另外下載約 4.6 GB）：

```bash
bash scripts/start-localai.sh --install-backends
```

之後第一個終端保持 LocalAI 運行（只綁定 `127.0.0.1:8080`，Ctrl+C 停止）。
這個指令不會下載任何東西，缺少 image 或 backend 時會說明原因並結束：

```bash
bash scripts/start-localai.sh
```

模型設定在 `scripts/localai-models.yaml`。容器名稱 `meetscribe-localai`，
backend 放在專用的 volume `meetscribe-localai-backends`。第一次請求會載入模型：
Breeze 約 5 秒，Gemma 約 1.5 分鐘。

另一個終端：

```bash
uv run --no-sync meetscribe run /path/to/meeting.m4a --title "會議" -o ~/Meetings/meeting.md
```

輸出包含 Markdown、JSON sidecar 以及可續跑的 `.md.work/`。新建的檔案權限是 0600、目錄是 0700，
既有目錄的權限不變。`-o` 的名稱若不是 `.md` 或 `.markdown` 結尾，會自動加上 `.md`；
不會覆寫不是 meetscribe 產生的檔案。
LLM 階段失敗時，修正後用原命令加 `--resume`，不用重做 ASR。

### 從舊版腳本升級

舊版使用 `local-ai-intel-backends` 這個 volume。其他 LocalAI 容器也可能掛載它並寫入，
而裡面的程式會處理會議內容，所以新版改用專用的 volume。執行一次 `--install-backends`
重新安裝即可；不建議複製舊 volume，因為無法確認內容沒有被改過。舊 volume 不會被刪除。
想暫時沿用舊的：

```bash
MEETSCRIBE_LOCALAI_BACKENDS_VOLUME=local-ai-intel-backends bash scripts/start-localai.sh
```

### 容器的限制

- LocalAI 沒有設定 API key，本機上的其他程式都能呼叫它。腳本關閉了跨來源（CORS）存取、
  安裝或修改模型和 backend 的 gallery API、MCP（含可代抓網址的 `/api/cors-proxy`）和網頁介面。
- gallery 清單設為空，LocalAI 啟動時不會下載清單，也不會每 6 小時檢查 backend 更新。
- 容器不具任何 Linux capability、不能取得新權限（`no-new-privileges`），backend 以唯讀掛載。
  **這三項是依 v4.11.0 原始碼判斷可行，還沒有在實際 GPU 上測試。** 如果 LocalAI 因此無法啟動或
  找不到 GPU，用 `MEETSCRIBE_LOCALAI_HARDENING=off bash scripts/start-localai.sh` 關閉這三項。
- 沒有 capability 的 root 讀不到其他使用者權限為 0600 的檔案。腳本發現模型檔讀不到時會列出檔名，
  用 `chmod a+r` 開放讀取即可（模型是公開的權重，不含會議內容）。
- 處理真實會議時不要開啟 debug log（`LOCALAI_LOG_LEVEL=debug` 或 `DEBUG=true`），
  LocalAI 會把逐字稿寫進 log。

### 升級 LocalAI

image 和兩個 backend 都以 digest 固定在 `scripts/start-localai.sh` 開頭，因為 `latest-*` tag
會跨主要版本移動。三個 digest 要一起換成同一版：

1. 看 [release notes](https://github.com/mudler/LocalAI/releases) 和
   [安全公告](https://github.com/mudler/LocalAI/security/advisories)。
2. 查 digest。image 先 pull 再看，backend 直接問 registry（另一個 tag 結尾是 `llama-cpp`）：

   ```bash
   version=v4.12.1
   docker pull "localai/localai:$version-gpu-intel"
   docker image inspect --format '{{index .RepoDigests 0}}' "localai/localai:$version-gpu-intel"
   curl -sSI -H 'Accept: application/vnd.oci.image.index.v1+json' \
     "https://quay.io/v2/go-skynet/local-ai-backends/manifests/$version-gpu-intel-sycl-f16-whisper" |
     grep -i docker-content-digest
   ```

3. 更新腳本裡的 digest 和版本註解，用新的 volume 名稱安裝並測試，舊的留著以便退回：

   ```bash
   export MEETSCRIBE_LOCALAI_BACKENDS_VOLUME=meetscribe-localai-backends-test
   bash scripts/start-localai.sh --install-backends
   bash scripts/start-localai.sh
   ```

只想暫時換 image 時可設定 `MEETSCRIBE_LOCALAI_IMAGE`，但 backend 仍是腳本固定的版本。

## 效能紀錄（2026-11-13，Arc B390，Core Ultra X7 358H，30 GB）

用 espeak-ng 合成的 10 分鐘雙軌中文會議（mic 和 system 兩軌，共 175 句）測試：

| 階段 | 時間 | 備註 |
| --- | --- | --- |
| ASR mic（含 Breeze 冷載入） | 70 s | GPU 計算引擎約 70–100% 忙碌，容器 CPU 約 1.1 核 |
| ASR system | 52 s | 約 11.5 倍即時 |
| Gemma 冷載入 | 約 80 s | SYCL 關閉 mmap，等於整個 7.4 GB 複製一次 |
| 潤稿（本機 Gemma） | 超過 600 s，逾時 | 第一批輸入 6487 token，處理約 460 tok/s；生成約 10 tok/s 起跳，持續負載後掉到 4.5–5.3 tok/s |

- 兩個模型都載入後，主機的 MemAvailable 少了約 13.5 GB；只用 Breeze 時約 4 GB。
- 持續生成 15–30 秒後，`throttle/reasons` 顯示 `pl1`，GPU 從 2500 MHz 被壓到 1000 MHz。
  同時 llama.cpp 用了約 11 顆 CPU 核心空轉等待，跟 GPU 搶同一份功耗額度。
  之後如果要改回本機 LLM，可以先在模型 YAML 設定 `threads: 2` 再量一次。

## 已知問題與設定

- **睡眠喚醒後 GPU 會失效**：筆電睡眠再喚醒後，第一個 SYCL 工作會卡住，接著 kernel 重置
  GPU 引擎，LocalAI 回 `UR_RESULT_ERROR_DEVICE_LOST`。喚醒後請先執行
  `docker restart meetscribe-localai`。
- **上傳大小**：LocalAI 預設上傳上限是 15 MB，大約只能處理 7.8 分鐘的 16 kHz 單聲道音軌。
  `start-localai.sh` 已改為 2048 MB（`LOCALAI_UPLOAD_LIMIT`）。

- SYCL whisper 的 oneDNN matmul 在 B390 上會 abort（`could not create a memory
  object`），所以 `start-localai.sh` 預設 `GGML_SYCL_ENABLE_DNN=0`。主機上設定的
  `GGML_SYCL_*` 環境變數都會傳進容器，可用來覆寫。
- LocalAI 不採用請求中的 `chat_template_kwargs`，Gemma 的 thinking 由
  `localai-models.yaml` 的 `reasoning.disable: true` 關閉。
- LocalAI 的轉錄只回傳段落時間，沒有逐字時間戳。
- 缺少 backend 時（例如重建 volume 後），執行 `bash scripts/start-localai.sh --install-backends`。

## Token 與金鑰

token 只從環境變數讀取。不要在 `~/.bashrc` 裡 `export`，否則從 shell 啟動的每個程式都拿得到。
把 token 存在 repo 以外、權限 0600 的檔案。執行下面的指令後貼上 token 再按 Enter；
輸入不會顯示，也不會留在 shell history。檔案已存在時會報錯而不會覆寫，要換 token 請先刪除舊檔：

```bash
bash -c '
  set -eu -o noclobber
  umask 077
  mkdir -p ~/.config/meetscribe
  read -rsp "Token: " token; echo
  printf "%s\n" "${token:?}" > ~/.config/meetscribe/"$1"
' _ slack-token
```

其他 token 把最後的 `slack-token` 換成別的檔名，例如 `llm-key`。只在執行 meetscribe 時帶入：

```bash
SLACK_BOT_TOKEN="$(cat ~/.config/meetscribe/slack-token)" \
  uv run --no-sync meetscribe publish ~/Meetings/meeting.md
```

以上兩段在 bash、zsh 和 fish 都能用。每次輸入太長時，可以在 `~/.bashrc` 或 `~/.zshrc` 定義函式
（fish 的語法不同）；變數只存在於這個指令和它啟動的程式。
把 `/path/to/meet-scribe` 換成專案路徑，用不到的變數刪掉：

```bash
meetscribe() {
  SLACK_BOT_TOKEN="$(cat ~/.config/meetscribe/slack-token)" \
  LLM_API_KEY="$(cat ~/.config/meetscribe/llm-key)" \
    uv run --no-sync --project /path/to/meet-scribe meetscribe "$@"
}
```

之後用 `meetscribe run …` 取代 `uv run --no-sync meetscribe run …`。
`MEETSCRIBE_PUBLISH_TOKEN` 和 `HF_TOKEN` 也用同樣方式。

- 照舊版說明設定過的話，刪掉 `~/.bashrc` 裡的 `export SLACK_BOT_TOKEN=…`、
  `export MEETSCRIBE_PUBLISH_TOKEN=…`，再重新登入。
- 既有的 token 檔和 `.env` 檔都要限制權限，例如 `chmod 600 ~/.config/meetscribe/slack-token .env`。
  meetscribe 不會自動讀取 `.env`。

## 推送到 Slack

`meetscribe run` 跑完會依 `[publish]` 設定推送：摘要、重點、決議、待辦當作訊息，
完整的 `.md` 當作附件。送不出去時存到 `~/.local/state/meetscribe/outbox/`（0600），
之後用 `meetscribe publish --flush` 補送；部分對象失敗時只補送沒送成功的對象。
`polish_mode` 為 `agent` 或 `none` 時筆記沒有完成的摘要，`auto = true` 不會自動推送，
只顯示訊息；要推送請加 `--publish`，或之後執行 `meetscribe publish`。
詳見下方「補送未送出的筆記」。

### 直接用 Slack API（`kind = "slack"`）

1. 到 api.slack.com/apps，選擇 *Create New App → From an app manifest*，
   貼上 `deploy/slack/manifest.yaml`，安裝到 workspace。
2. 把 *Bot User OAuth Token*（`xoxb-…`）存成 `~/.config/meetscribe/slack-token`，
   只在執行 meetscribe 時帶入，做法見上方「Token 與金鑰」。

   manifest 關閉了 token rotation（`token_rotation_enabled: false`），所以這個 token
   **不會過期**，外洩後在撤銷之前一直有效。懷疑外洩時，到 App 的 *OAuth & Permissions* 頁撤銷 token，
   再重新安裝 App 取得新的。不要自行開啟 rotation：開啟後 token 每 12 小時過期，
   meetscribe 不會自動更新，而且 Slack 不允許再關閉。

3. 在要發送的頻道執行 `/invite @meetscribe`。
4. 在 `~/.config/meetscribe/config.toml` 設定發送對象，只能用 ID：

   ```toml
   [publish]
   kind = "slack"
   auto = true
   slack_targets = ["C0123ABCD", "U0456EFGH"]   # 頻道 ID；使用者 ID 會發私訊
   ```

   頻道 ID 在頻道詳細資料的 About 分頁最下方；使用者 ID 在個人檔案的 ⋮ → Copy member ID。
5. 用既有的會議記錄測試：`uv run --no-sync meetscribe publish ~/Meetings/meeting.md`

團隊 workspace 改用同事建立的 Slack App 時，只要換掉 token 和 `slack_targets`。
那個 App 需要相同的 scopes。要切換 workspace，可以用另一份設定檔加 `-c`，
並用 `slack_token_env` 指定另一個環境變數。

### 透過 n8n（`kind = "webhook"`）

拿不到 bot token 時，改用團隊的 n8n.cloud 或自架的 n8n，設定見 `deploy/n8n/README.md`。

### 補送未送出的筆記

```bash
uv run --no-sync meetscribe publish --flush                  # 預設設定檔
uv run --no-sync meetscribe -c work.toml publish --flush     # 另一份設定檔
```

所有設定檔共用同一個 outbox。每筆會記錄發送方式和目的地的雜湊值（不含 URL 或 token），
`--flush` 只送出符合目前設定的筆記，其他的會跳過、留在 outbox 並列出原因：

- webhook：`[publish].url` 必須和當初完全相同。
- Slack：必須是同一個 workspace 和 bot，而且未送達的對象都還在 `slack_targets` 裡。
  token 開頭是 `xoxb-數字-數字-` 時，用這兩段數字辨識；換新 token 後數字通常不變，但 Slack
  沒有公開保證這個格式，數字變了就會跳過。其他格式以整個 token 辨識，換新後就是不同目的地，
  例如開啟 token rotation 的 `xoxe.xoxb-…` 每 12 小時就會換。
- 舊版留下的筆記沒有記錄目的地，一律跳過。

確認內容可以送到目前設定的目的地後，用 `--send-here` 指定送出（可重複指定），
可以寫檔名，或 outbox 內檔案的完整路徑；其他位置的檔案會被拒絕。
舊版的筆記，或是更改 webhook URL 之後，都用這個方式：

```bash
uv run --no-sync meetscribe publish --flush --send-here 2026-01-02T100000-0123456789abcdef.json
```

符合目前設定的其他筆記也會一併送出。Slack 筆記若已記錄未送達的對象，仍只送給那些對象，
不會改送目前的 `slack_targets`；要送到別的頻道，請改用 `meetscribe publish NOTE.md` 重新發送。

格式損壞的檔案和 symbolic link 一律不送，會列出原因並留在 outbox，其他筆記照常送出。
同時間只能有一個 `--flush`，第二個會直接報錯（結束代碼 `1`）；這時 `run` 和 `publish` 仍可存入新筆記。

結束代碼：`0` 表示指定的筆記已送出，且 `--flush` 後 outbox 是空的；`1` 表示發送失敗、設定錯誤，
或 `--flush` 後仍有筆記留在 outbox（包含跳過的）。

### 轉址和 proxy

webhook、Slack、ASR 和 LLM 的請求都不會跟隨轉址（3xx），以免內容或金鑰送到別的主機。
看到轉址錯誤時，請把設定改成最終的 URL。本機位址（`localhost`、`127.0.0.0/8`、`::1`、`0.0.0.0`、`::`，
包含 `127.1` 這類簡寫）一律直接連線，不經過 `HTTP_PROXY` 等環境變數指定的 proxy；
其他主機仍照這些變數處理。

這些請求的錯誤和進度訊息只顯示 URL 的協定、主機和 port。webhook 失敗時只顯示狀態碼，不顯示回應內容；
ASR 和 LLM 伺服器的錯誤內容會保留，但其中若出現設定的 URL 路徑、查詢字串或帳密，會以 `…` 取代。
第三方套件下載模型不經過這些規則。`[publish].url` 和 `[asr].server_url` 不能包含
`使用者:密碼@`；webhook 的密鑰請放在 `token_env` 指定的環境變數。

設定檔中名稱像密鑰的項目（例如 `slack_token`）會直接報錯，其他不認得的項目會忽略並顯示警告。
連到其他主機的 URL 若使用 `http://` 也會顯示警告；經過 WireGuard 等加密網路時可以忽略。

## 錄音（需手動開始）

```bash
uv run --no-sync meetscribe devices
take=~/Meetings/take-$(date +%Y%m%d-%H%M%S)
uv run --no-sync meetscribe record --duration 60 -o "$take"
uv run --no-sync meetscribe run "$take" -o "$take.md"
```

可用 `--mic-device` / `--system-device` 指定裝置。請先確認參與者同意錄音。

## 無 LLM 逐字稿

```bash
uv run --no-sync meetscribe transcribe /path/to/meeting.m4a --no-polish -o ~/Meetings/raw.md
```

## 重新轉換 Breeze-ASR-25

```bash
git clone https://github.com/ggml-org/whisper.cpp.git
git -C whisper.cpp checkout 96ec4d9823e9d0211944172da35f9f29134af990  # v1.9.6
git clone https://github.com/openai/whisper.git
git -C whisper checkout 31243bad24cc746f07d4c8bfdd2d974872cb1803  # v20250625
uv run --no-project --python 3.12 --exclude-newer 2026-12-20T00:00:00Z \
  --with huggingface_hub==2.8.0 --with torch==2.16.0 --with transformers==5.27.1 \
  python scripts/convert_ggml.py --convert --whisper-cpp whisper.cpp --whisper-repo whisper \
  --output ~/.local/share/meetscribe/models/ggml-breeze-asr-25.bin
```

完成後可刪除兩個 clone 和 `~/.cache/huggingface/hub/models--MediaTek-Research--Breeze-ASR-25`
（腳本只下載固定版本的 safetensors 權重和 tokenizer，不含訓練狀態和 pickle 檔）。

## 重建 Python 環境

```bash
uv sync --python 3.12 --extra faster-whisper --extra capture-linux --extra audio
```

一般使用 `uv run --no-sync`，避免不帶 extras 的同步移除錄音依賴。
