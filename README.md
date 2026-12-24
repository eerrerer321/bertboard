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

原作者的 111 組評估會指定出錯位置和候選字，測量候選排序。

| 指標 | 這個版本（BERT） | 原版（Jev，原作者 2026-10-03 公布） |
| --- | --- | --- |
| 錯字改對 | 102 / 111 | 100 / 111 |
| 原本正確、沒改壞 | 107 / 111 | 109 / 111 |
| 固定候選的整句案例 | 3 / 4 | 4 / 4 |

這項評估跳過可疑字篩選與整句預改，無法單靠它判斷實際打字的表現。

另有 [85 組日常錯句](tests/replay.tsv)，前 55 組用於開發，後 30 組原為保留組，本次也已用於比較策略。每組測錯句和正確句各一次。模擬候選頁刻意納入正解與 BERT 建議字，再用同音字補到最多九項。實際微軟注音不一定提供這些字。

| 指標 | 逐字判斷（歷史） | 相鄰兩字連著判斷（52dd01f） | 本版分段回放 |
| --- | --- | --- | --- |
| 整句改對 | 67 / 85 | 78 / 85 | 79 / 85 |
| 原本正確、沒改壞 | 81 / 85 | 80 / 85 | 81 / 85 |

一般回放有兩次因篩選超過 5 秒而中止。分段回放先記下每句的篩選結果，再由實際 C# 選字流程讀取模擬候選、呼叫 BERT 複核。上表包含篩選超時的句子，日常使用時程式不會無限等待。測試不操作鍵盤或視窗，也無法驗證游標範圍及貼上是否成功。

### 速度

在 Intel Core 7 150U 筆電（只用 CPU）實際使用，8 個字的句子從觸發到改好：

| | 時間 | 紀錄 |
| --- | --- | --- |
| 換成 BERT、仍逐字讀取 | 約 4.5 秒 | 2 次，不含等待按 Tab 的時間 |
| 只讀可疑字 | 約 2.8 秒 | 1 次，句中有 2 處錯字 |

上表是加入相鄰兩字判斷之前的少量紀錄。實際等待還包含候選窗操作、前文長度和電腦負載。

新版先讀完整上下文，再只對遮罩位置計算詞表分數（需下方可選的優化模型）。第一輪只有一個可疑字且分數差大於 3 時，直接進入候選複核。多處錯字仍可反覆檢查，依已處理的輸入長度與遮罩數限制額外重掃，最多五輪。

在同一台筆電交錯測試 72 筆輸入時，單看可疑字篩選，原版 BERT 中位數 332 ms，改用遮罩輸出和向量化正規化後為 241 ms。這一步的可疑位置與建議句在 72 筆都相同。這是加入提前停止和用字保護前的單項實驗，不能當成新版整體耗時。

另一次比較從 85 組中每隔五組抽一組，錯句、正確句各測一次，逐組交替新舊版順序。34 筆中有 32 筆新版篩選較快。兩次實驗的句子與系統負載不同，請在同一輪內比較。

| CPU 篩選（不含候選複核和視窗操作） | 52dd01f | 本版含優化模型 |
| --- | --- | --- |
| 中位數 | 1,559 ms | 767 ms |
| 超過 5 秒 | 8 / 34 | 2 / 34 |

另將新版全部 170 句輸入各跑兩次，兩輪篩選中位數分別為 779 ms 及 1,161 ms，超過 5 秒的分別有 5 句及 29 句。兩輪分段回放的選字成績相同，耗時差異仍大。

## 安裝

需要 Windows 10 / 11 x64、內建的微軟注音，以及 Python 3（開發時使用 3.10）。`python` 必須能在命令列直接執行。

```powershell
git clone https://github.com/eerrerer321/bertboard.git
cd bertboard
python -m pip install onnxruntime numpy
powershell -NoProfile -ExecutionPolicy Bypass -File download-models.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1
```

可選的 CPU 優化需要在已具備 Python 套件 `onnx` 的環境下執行一次 `python server/optimize_model.py`。轉換器會核對原模型的 SHA-256，在 `local/models/bert-base-int8/` 另存 `masked_int8.onnx`（約 100 MB）。重新啟動程式後自動使用；未轉換時直接使用原始模型，日常推論只需 `onnxruntime` 和 `numpy`。兩個模型都不要提交到 Git。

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
4. 以整句建議為起點，逐輪複核微軟注音的候選。複核請求失敗或缺少必要答案時取消修改。保留使用者選擇的「你／妳、他／她」，也避免把「闆、裡、週」分別改成「板、里、周」。這些保護可能略過少數使用者確實想改的字。
5. 讀不到組字內容或候選窗與文字不符時，退回原版的逐字讀取。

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

第一行是單元測試。第二行加跑 111 組評估，需要 Jevboard 正在執行。也可以在專案根目錄使用獨立測試，不必啟動系統匣程式。

```powershell
python tests/test_scorer.py
python tests/replay.py --live
python tests/replay.py --limit 1
python tests/replay.py
python tests/replay.py --staged
```

第一行測推論和保護規則，若兩個模型都在也會比對輸出。接著依序測固定候選、試跑一組、按平常時限回放全部 85 組。最後一行改用分段回放，會列出篩選耗時中位數與超過 5 秒的筆數，後續回放計時不含篩選。回放會暫時編譯測試程式，啟動獨立的本機服務，在結束時關閉。判斷錯誤會列出案例；缺檔、逾時或評估未跑完則回傳非零退出碼。遇到篩選逾時，請不要把部分結果算成完整成績。

## 來源與授權

- 程式碼：[MIT](LICENSE)，原作者 [AsheeHuang](https://github.com/AsheeHuang/Jevboard)。
- 模型：[Xenova/bert-base-chinese](https://huggingface.co/Xenova/bert-base-chinese)，是 [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese)（Apache-2.0）的 ONNX int8 版本。
- 注音對照表：[小麥注音 McBopomofo](https://github.com/openvanilla/McBopomofo)（MIT）。

模型與對照表不包含在這個 repo 裡，由 `download-models.ps1` 從上述來源下載。
