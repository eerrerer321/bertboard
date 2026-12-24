# bertboard

> **這是 [AsheeHuang/Jevboard](https://github.com/AsheeHuang/Jevboard) 的改良版（fork）。**
> 原始構想、微軟注音候選窗的讀取與套用、浮窗、判斷規則與評估集，都出自原作者 [AsheeHuang](https://github.com/AsheeHuang)。
> 這個版本把線上的 Jev API 換成在自己電腦上執行的 BERT，並縮短等待時間。與原作者、Jev、微軟無關，問題請回報在這個 fork。
>
> 專案名稱是 bertboard，程式本身沿用原名，所以執行檔、系統匣圖示與紀錄檔資料夾仍叫 `Jevboard`。

用微軟注音打完一句話，**先不要按 Enter**，連按兩下 Caps Lock，選錯的同音字就會自動改好。不需要網路，也不需要 API key。

```
輸入法結果：我想在去一次芮氏
自動改成：  我想【再】去一次【瑞士】
```

目前是概念驗證，不是成熟的產品。

## 和原版的差異

| 項目 | 原版 | 這個版本 |
| --- | --- | --- |
| 判斷同音字 | 線上 Jev API，需要網路與 API key | 本機 BERT 填空模型，離線、免 key |
| 打字內容 | 句子與前文會傳到 `api.typesafe.ai` | 只在自己的電腦內處理 |
| 套用方式 | 浮窗列出建議，按 Tab 套用 | 有把握的直接改，沒把握的保持原樣 |
| 讀取候選字 | 逐字打開每個字的候選窗 | 先找出可疑的字，只打開那幾個字；讀不到文字的程式退回逐字讀取 |
| 額外需求 | 無 | Python、`onnxruntime`、`numpy`，以及約 104 MB 的模型檔 |

想要套用前先確認、或不想安裝 Python，請用[原版](https://github.com/AsheeHuang/Jevboard)。

### 準確度

使用原作者的 111 句評估集，採用門檻也沿用原設定：

| 指標 | 這個版本（BERT） | 原版（Jev，原作者 2026-10-03 公布） |
| --- | --- | --- |
| 錯字改對 | 102 / 111 | 100 / 111 |
| 原本正確、沒改壞 | 107 / 111 | 109 / 111 |
| 完整流程案例 | 3 / 4 | 4 / 4 |

這項評估直接提供候選字，不包含「先找可疑字、先改整句」那一步。單獨測試時，102 句能改對的錯字中有 100 句會被找出來。

評估集多半一句只錯一處。另外自編 85 句較接近日常的錯句（常一句錯好幾處），以模擬的候選字走完整流程：

| 指標 | 逐字判斷 | 相鄰兩字連著判斷（目前） |
| --- | --- | --- |
| 整句改對 | 67 / 85 | 78 / 85 |
| 原本正確、沒改壞 | 81 / 85 | 80 / 85 |

其中 55 句在調整做法時看過，30 句是調整後才測的（25 → 28）。句子不多，日常使用的準確度可能不同。

### 速度

在 Intel Core 7 150U 筆電（只用 CPU）實際使用，8 個字的句子從觸發到改好：

| | 時間 | 紀錄 |
| --- | --- | --- |
| 換成 BERT、仍逐字讀取 | 約 4.5 秒 | 2 次，不含等待按 Tab 的時間 |
| 只讀可疑字 | 約 2.8 秒 | 1 次，句中有 2 處錯字 |

測量次數很少，只供參考。微軟注音開、關一次候選窗各約 80 毫秒，所以速度主要取決於要打開幾個候選窗。在評估集裡，平均 8.6 個字的句子，有錯字時平均最多打開 1.3 次。上表是改成相鄰兩字連著判斷之前量的。

## 安裝

需要 Windows 10 / 11 x64、內建的微軟注音，以及 Python 3（開發時使用 3.10）。`python` 必須能在命令列直接執行。

```powershell
git clone https://github.com/eerrerer321/bertboard.git
cd bertboard
python -m pip install onnxruntime numpy
powershell -NoProfile -ExecutionPolicy Bypass -File download-models.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1
```

建置使用 Windows 內建的 C# 編譯器，不需要 Visual Studio。完成後執行 `bin\Jevboard.exe`：

1. 程式沒有主視窗，只在系統匣顯示圖示。執行檔未簽章，SmartScreen 可能會顯示警告。
2. 在圖示上按右鍵，勾選「啟用」。
3. 等幾秒讓模型載入。

`bin`、`server`、`local` 三個資料夾要放在一起，不能只複製執行檔。

## 使用方式

| 按鍵 | 時機 | 動作 |
| --- | --- | --- |
| Caps Lock 連按兩下 | 組字中，還沒按 Enter | 判斷整句並直接改字 |
| Esc、其他按鍵、切換視窗 | 改字之前 | 取消 |
| Caps Lock 單按 | 中文模式 | 照常切換中英，會延遲 350 毫秒 |

改完之後：

- 能直接讀到文字的程式（例如 Chromium、Electron、WPF）會貼上整句，句子就此送出。
- 其他程式用候選窗的數字鍵改字，句子仍在組字中，最後要自己按 Enter。

## 運作方式

1. 連按兩下 Caps Lock 後，比較游標在句首與句尾時讀到的文字，得出還沒送出的句子。
2. 本機服務 [`server/bert_server.py`](server/bert_server.py) 逐一遮住每個字（以及相鄰兩個字），用注音對照表找出讀音相同、但更合前後文的字，標為可疑。相鄰兩個字會先決定前一個，再看後一個接不接得上，讓兩字合起來像一個詞。
3. 只打開可疑字的候選窗，讀取微軟注音實際提供的候選字。
4. 有把握的先整句改好，其餘可疑的字再由 BERT 比較各候選字放進整句的機率，達到門檻才改。只會改成微軟注音候選窗裡有的字。
5. 任何一步對不上（讀不到文字、候選窗與文字不符等），就退回原版的逐字讀取。

本機服務沿用 Jev `/v1/systemone` 的請求格式，另外加上 `keep` 欄位和 `/suspects` 端點。它只監聽 `127.0.0.1:8012`，隨 Jevboard 啟動與結束。

`docs/` 裡的文件由原作者撰寫，說明的是原版：[運作原理](docs/how-it-works.md)、[prompt 設計](docs/prompt-design.md)、[評估方法](docs/evaluation.md)。候選窗讀取與按鍵處理的部分仍然適用。

## 隱私

- 打字內容只在本機的 Jevboard 與 BERT 服務之間傳遞，不會上傳。只有安裝時需要連網。
- 紀錄檔在 `%LOCALAPPDATA%\Jevboard\jevboard.log`，只記錄事件、耗時、候選編號與機率，不記錄句子；只保留最近 7 天，過期的會自動刪除。
- 以貼上方式套用時會暫時使用剪貼簿，之後還原文字內容；原本若是圖片等非文字內容則無法還原。

## 已知限制

- **會改錯字，而且不會先問。** 量詞與代名詞較容易出錯，例如曾把「一支筆」改成「一隻筆」、「它該換了」改成「他該換了」。重要內容請再看一遍。
- 只能改同音字。音打錯的字（例如把「應該」打成「因該」）找不出來。
- 可能換成另一種寫法，例如「老闆」變「老板」、「下週」變「下周」。
- 連續幾個字都選錯時不一定救得回來，例如「留言妃與」沒有改成「流言蜚語」。
- 只讀候選窗第一頁，正確的字在後面幾頁時無法修正。
- 讀不到文字的程式（例如傳統的 Windows 輸入框）仍要逐字讀取，速度較慢，候選窗也會閃動。
- 快速讀法在 RichTextBox 與 WPF 輸入框驗證過，其他程式尚未逐一測試。

沒有反應時，先看紀錄檔最後幾行。`bert server files missing` 表示模型沒下載完整；服務無法啟動時，請確認 `python -c "import onnxruntime, numpy"` 能正常執行。

## 測試

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tests\run-tests.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File tests\run-tests.ps1 -Live
```

第一行是單元測試。第二行加跑 111 句評估，Jevboard 必須正在執行。

## 來源與授權

- 程式碼：[MIT](LICENSE)，原作者 [AsheeHuang](https://github.com/AsheeHuang/Jevboard)。
- 模型：[Xenova/bert-base-chinese](https://huggingface.co/Xenova/bert-base-chinese)，是 [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese)（Apache-2.0）的 ONNX int8 版本。
- 注音對照表：[小麥注音 McBopomofo](https://github.com/openvanilla/McBopomofo)（MIT）。

模型與對照表不包含在這個 repo 裡，由 `download-models.ps1` 從上述來源下載。
