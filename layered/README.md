# 多圖層編輯：圖層系統與編輯器

**RQ2、RQ3 的結果與分析見 [多圖層實驗報告](../reports_layered/README.md)。**

RQ2 人工驗證請看[標註工具與操作說明](review/README.md)。[評分程式](scripts/score_human.py)讀取[第一輪標註](../reports_layered/data/human_labels_1.csv)，統計結果收錄於 [多圖層實驗報告](../reports_layered/README.md)。

圖層系統的程式、測試和文件全部在 `layered/`，只 import `ldb/`，不修改它。輸出放 `out/layered/`（不進 git）。

## 執行

以下指令都在 repo 根目錄執行，環境安裝方式見根目錄的 README。

```bash
python -m pytest layered/tests -q -p no:cacheprovider -W ignore   # 沒有 GPU 時會自動跳過真實模型的測試
CUDA_VISIBLE_DEVICES=<GPU> python -m layered.ui.server             # 開 http://localhost:7860
```

伺服器只接受本機連線。在遠端機器上執行時，用 VS Code 的 port forwarding，或 `ssh -L 7860:localhost:7860 <主機>`。一次只支援一位使用者、一張圖。

## 圖層 API

```python
from ldb import LDBEditor, EditParams
from layered import LayerStack

ed = LDBEditor()
st = LayerStack(ed, ed.generate("photo of a beach", seed=0))     # 或 ed.invert(圖片, prompt)
a = st.add(EditParams(mask=mask, prompt="a white boat", n=18, strength=0.5))
out = st.render()                                                # EditState；只重算有變的圖層
st.update(a, seed=7); st.set_visible(a, False); st.move(a, 0); st.remove(a); st.undo()
st.report                                                        # 這次重算了哪些層、編輯和反轉各花幾秒
st.save("out/layered/projects/demo"); LayerStack.load(ed, "out/layered/projects/demo")
```

## 和 `LDBEditor.apply_layers` 的差別

| | `apply_layers`（核心） | `LayerStack` 預設 |
|---|---|---|
| 重疊的圖層 | 有快取的 Z_r 就直接用 | 反轉前一層的輸出（論文 3.3.1） |
| 反轉用的 prompt | 原圖的 prompt | 原圖 + 可見圖層的 prompt |
| 反轉的起點 | 解碼後的圖片 | 快取的 Z_N，少一次 VAE 來回 |
| 反轉結果 | 每次重做 | 存起來重用，和原本的軌跡分開存 |

不重疊而且不需要反轉時，兩者的結果完全相同（有測試）。

**為什麼重疊時要反轉：** 兩層的 n 相同時，前一層快取的 Z_r 只是「原圖 + 注入的噪聲」，前一層的內容還沒長出來，後一層看不到它。實測（2 組圖 × 3 個 seed，`python -m layered.scripts.compare_overlap`）：沿用快取時，第二層會重畫一個新物件；先反轉則是在前一層的結果上修改。反轉用的 prompt（`base` 或 `concat`）差別不大。這只是看圖的初步觀察，還沒算指標。**正式實驗 35 組看下來兩者各有取捨，哪種做法較好還沒有定論**，見 [多圖層實驗報告](../reports_layered/README.md)。

實驗用的選項：

- `reuse`：`"auto"`（預設）、`"invert"`（每層都反轉）、`"cache"`（核心 `apply_layers` 的規則）。
- `caption`（反轉用的 prompt）：`"concat"`（預設）、`"base"`、`"last"`、`"empty"`。
- `cache_size=0`：不保留歷史結果。**RQ3 量重建成本時要用這個**，否則復原和重新顯示圖層幾乎不花時間。

## MagicBrush 資料

從 Hugging Face `osunlp/MagicBrush` 下載 dev 和 test（約 4.3 GB），放在 `data/MagicBrush/`（不進 git）：

```bash
python -c "from huggingface_hub import snapshot_download as d; d('osunlp/MagicBrush', repo_type='dataset', local_dir='data/MagicBrush', allow_patterns=['data/test-*', 'data/dev-*', '*.json'])"
python -m layered.scripts.magicbrush_stats      # 重疊統計和檢查用的對照圖
```

| | 多輪的組數 | 有重疊（IoU ≥ 0.10）的組數 | 第 1、2 輪重疊的組數 |
|---|---|---|---|
| dev | 166 | 38 | 21 |
| test | 319 | 63 | 40 |

- 編輯區是遮罩的**透明**部分，不是資料集說明寫的白色區域。
- `caption` 是累積的，會提到前幾輪的編輯；`local` 偶爾也會。測試隱藏圖層時不能直接拿來當 prompt。
- dev 沒有圖片描述，只有編輯指令。
- 少數遮罩標錯位置（例如 test 的 160864 第 2 輪），挑案例時要看圖。

## 實驗結果

[Google Drive：ldb_result](https://drive.google.com/drive/folders/1BYk6HhKxXgcYF8GXoWBHMj-zRJwcsXOB?usp=sharing)

## 檔案

```
layers.py                    LayerStack：圖層操作、重算、復原、存檔
magicbrush.py                MagicBrush 讀取器
ui/server.py, ui/index.html  編輯器
scripts/magicbrush_stats.py  遮罩重疊統計
scripts/compare_overlap.py   重疊圖層的對照圖
scripts/case_candidates.py   產生候選案例和檢查圖
scripts/run_rq2.py           RQ2 實驗（調參和正式）
scripts/sheet_tune.py        調參的對照圖
scripts/analyze_rq2.py       RQ2 統計（重疊／不重疊分開，以組為單位 bootstrap 1000 次）
scripts/sheet_rq2.py         RQ2 的對照圖，給人工檢查
scripts/run_rq3.py           RQ3 計時（GPU 必須空閒）
scripts/analyze_rq3.py       RQ3 統計：總時間、損益兩平點、重建成本
cases/                       固定的案例（rq2_cases）、調參案例（dev_cases）、實驗設定（rq2_protocol、rq3_protocol）
tests/test_layers_logic.py   圖層邏輯（CPU，不需要模型）
tests/test_server.py         編輯器的 HTTP 介面（CPU）
tests/test_layers_gpu.py     真實模型，和核心的結果比對
```
