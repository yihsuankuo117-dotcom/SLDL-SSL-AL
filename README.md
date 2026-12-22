# SSL × AL：Semi-supervised Learning 與 Active Learning 的 2×2 比較（CIFAR-10）

SLDL 期末專題（主題 6：Learning with limited labels）的整合 Demo。
前兩個 Demo（[SLDL-Limited-Label](https://github.com/yihsuankuo117-dotcom/SLDL-Limited-Label)）分別示範了
semi-supervised learning（Demo 1：FixMatch）與 active learning（Demo 2：uncertainty sampling），
但兩者用的模型不同、無法直接比較。這個 repo 把兩者放進**同一個模型、同一組起始標籤、同樣的標註預算**裡比較。

## Research question

標註預算有限時，「**怎麼用沒標籤的圖**」（semi-supervised）和「**該挑哪些圖來標**」（active learning），
哪一個幫助比較大？兩者疊加有沒有加成？

|  | Random 挑圖 | Uncertainty（entropy）挑圖 |
|---|---|---|
| **Supervised**（只用有標籤的圖） | ① baseline | ② active learning |
| **FixMatch**（也用沒標籤的圖） | ③ semi-supervised | ④ SSL + AL |

## Setting

| 項目 | 設定 |
|---|---|
| 資料 | CIFAR-10：50,000 張訓練圖當作 pool（標籤藏起來，被挑中才揭曉），10,000 張測試圖只用來評估 |
| 起始標籤 | 250 張，每類 25 張，**和 Demo 1 完全相同的 250 張**（`splits/cifar10_250_seed0.json`）；4 個 cell 都從這裡出發 |
| 預算 | 250 → 500 → 1,000 → 2,000 張（每輪標註量翻倍，共 4 個點）；①② 另外加跑 4,000、8,000 張，③④ 加跑 4,000 張（目前 seed 1、4） |
| 模型 | WRN-28-2（1.5M 參數），**每一輪都從頭訓練**；和 Demo 1、FixMatch 論文相同 |
| 訓練設定 | FixMatch 論文 Table 2：SGD + Nesterov（0.9），lr 0.03 + cosine decay，weight decay 5e-4，B = 64，μ = 7，τ = 0.95，EMA 0.999；每輪 2^16 = 65,536 步（論文 2^20） |
| Supervised | 同一個迴圈，只用有標籤的圖（無標籤 loss = 0），步數相同 |
| FixMatch | 弱增強圖產生偽標籤（信心 ≥ τ 才算），在強增強圖（RandAugment + Cutout）上算 cross-entropy |
| Random | 從還沒標註的圖中隨機挑 |
| Entropy | 用這一輪訓練好的 EMA 模型，對還沒標註的圖算 $-\sum_c p(c\mid x)\log p(c\mid x)$，挑最高的 |
| 評估 | 測試準確率（EMA 權重）；上限：supervised 用全部 50,000 張標籤 |

**公平比較**：同一個 seed 下，4 個 cell 的第 0 輪（250 張）完全相同；同一個訓練方法的第 0 輪只訓練一次，
random 和 entropy 兩個 cell 共用（`results/<train>_init_seed<seed>_n250/`）。之後兩者唯一的差別就是「挑哪些圖」。

## Repo 結構

```
SLDL-SSL-AL/
├── README.md               ← 本檔：問題、設定、執行步驟、結果
├── requirements.txt
├── demo_ssl_al.ipynb       ← 7 分鐘 Demo（只讀 results/，不重新訓練，CPU 幾十秒）
├── ssl_al/
│   ├── wrn.py              ← WRN-28-2（直接沿用 Demo 1）
│   ├── randaugment.py      ← FixMatch 的 RandAugment + Cutout（沿用 Demo 1）
│   ├── data.py             ← CIFAR-10、起始 250 張、弱 / 強增強
│   ├── trainer.py          ← 訓練一輪：supervised 或 FixMatch（Demo 1 的訓練迴圈）
│   ├── strategies.py       ← 挑圖：random、entropy（另附 least confidence、margin）
│   ├── al_loop.py          ← active learning 迴圈：訓練 → 評估 → 挑圖 → 標註 → 下一輪
│   └── plots.py            ← 表格與圖
├── scripts/
│   ├── run_cell.py         ← 跑 2×2 其中一格
│   ├── run_all.sh          ← 依序跑完 4 格 + full-label 上限 + 畫圖
│   └── plot_results.py     ← results/figures/*.png 與 summary.md
├── splits/                 ← 起始 250 張的 index（和 Demo 1 相同）
└── results/                ← 訓練紀錄與結果（小檔案進 git，權重不進 git）
```

## 軟體環境

- Python 3.10 以上（測試過 3.12），PyTorch 2.2 以上 + torchvision（GPU 版請依 <https://pytorch.org/get-started/locally/> 安裝）
- 其他套件：`pip install -r requirements.txt`（numpy、pandas、matplotlib、Pillow、jupyterlab）
- 本機測試環境：conda `pytorch_img`（Python 3.12、PyTorch 2.11 + CUDA 12.6）
- 正式訓練：ds04（NVIDIA GB10）

## 資料

CIFAR-10（約 170 MB）第一次執行時由 torchvision 自動下載到 `data/`（不進 git）。
官方網址：<https://www.cs.toronto.edu/~kriz/cifar.html>。若無法自動下載，手動下載
`cifar-10-python.tar.gz` 解壓縮到 `data/cifar-10-batches-py/` 即可。

## 執行步驟

### 0. 程式檢查（1–2 分鐘，不需要資料集，CPU / GPU 皆可）

```bash
python scripts/run_cell.py --train fixmatch --query entropy --synthetic \
    --budgets 20 40 80 --iters 8 --eval-every 4 --log-every 4 --workers 0 --batch-size 16 --mu 2
python scripts/plot_results.py --results results_synthetic
```

### 1. 正式訓練（ds04，GPU）

```bash
ssh ds04
source ~/.venv/bin/activate
git clone https://github.com/yihsuankuo117-dotcom/SLDL-SSL-AL.git && cd SLDL-SSL-AL
pip install -r requirements.txt

tmux new -s ssl_al
bash scripts/run_all.sh                    # seed 0，每輪 2^16 步
# Ctrl-b d 離開；tmux attach -t ssl_al 回來看進度
```

- 中斷後重新執行**同一個指令**即可：做完的輪次會跳過，做到一半的輪次從 `last.pt` 接續。
- 也可以單獨跑一格：`python scripts/run_cell.py --train fixmatch --query entropy --seed 0`
- 想跑短一點：`ITERS=32768 bash scripts/run_all.sh`；多個 seed：`SEEDS="0 1 2" bash scripts/run_all.sh`

**預估時間**（以 Demo 1 在 ds04 上的速度推算，seed 0，每輪 2^16 步）

| 項目 | 每輪 | 輪數 | 小計 |
|---|---|---|---|
| FixMatch | 約 2 小時 | 第 0 輪共用 1 次 + random 3 輪 + entropy 3 輪 = 7 | 約 14 小時 |
| Supervised | 約 1 小時 | 7 | 約 7 小時 |
| Supervised，全部 50,000 張標籤（上限） | 約 1 小時 | 1 | 約 1 小時 |

總共約 22 小時；`ITERS=32768` 約減半。不同 seed 可以同時在不同 GPU / tmux 視窗跑。

**分工：兩個人各跑一種訓練方法**

`TRAINS` 指定只跑哪一種訓練方法。同一種訓練方法的 random 和 entropy 共用第 0 輪，所以要由同一個人跑。

| 誰 | 跑哪幾格 | 指令 | 預估時間 |
|---|---|---|---|
| 組員 A | ① ② + 全部標籤的上限 | `TRAINS=supervised bash scripts/run_all.sh` | 約 8 小時 |
| 組員 B | ③ ④ | `TRAINS=fixmatch FULL=0 bash scripts/run_all.sh` | 約 14 小時 |

- 兩個人的 `ITERS`、`SEEDS` 必須相同，否則 4 格不能比較（預設都是 2^16 步、seed 0）。
- 兩邊的結果寫在不同資料夾（`results/supervised_*`、`results/fixmatch_*`），不會互相覆蓋。
- 各自跑完後 commit `results/` 並 push（先 `git pull --rebase`），再由任一人執行 `python scripts/plot_results.py` 畫圖。
  圖和 `all_rounds.csv` 不進 git，每個人在自己電腦上重新產生即可。
- 組員要 push 到這個 repo，需要先被加為 collaborator（Settings → Collaborators）；或用 `scp` 把 `results/` 傳給負責整合的人。

**多個 seed：依序跑或同時跑**

依序跑（最簡單，一個 tmux 視窗）：

```bash
TRAINS=supervised SEEDS="0 1 2 3 4" bash scripts/run_all.sh            # ① ②：約 35–50 小時
TRAINS=fixmatch FULL=0 SEEDS="0 1 2 3 4" bash scripts/run_all.sh       # ③ ④：約 70 小時
```

同時跑：每個 seed 開一個 tmux 視窗，各跑一個 seed。不同 seed 的結果寫在不同資料夾（`..._seed<k>`），互不影響。

```bash
tmux new -s fm0     # 每個視窗各執行一行，Ctrl-b d 離開後再開下一個
TRAINS=fixmatch FULL=0 SEEDS="0" bash scripts/run_all.sh --workers 4
tmux new -s fm1
TRAINS=fixmatch FULL=0 SEEDS="1" bash scripts/run_all.sh --workers 4
# ... fm2、fm3、fm4 同理
```

- **記憶體通常不是瓶頸**：每個程序約 2–4 GB（supervised）或 5–10 GB（FixMatch，每步 512 張圖），以上為估計值。
  真正的瓶頸是**同一張 GPU 的運算量**和**做資料增強的 CPU 核心**。
- **`--workers 4`**：每個程序預設 8 個資料載入 worker；同時跑多個時調低，避免 CPU 核心不夠、互相搶。
- **全部標籤的上限只要跑一次**：只讓一個視窗用 `FULL=1`（例如跑 seed 0 的 supervised），其他視窗都設 `FULL=0`。
- **`ITERS` 要一致**：所有視窗、所有組員用同樣的步數。
- **每個視窗最後都會執行 `plot_results.py`**，只是重畫圖，不影響訓練結果；全部跑完後再執行一次即可。

先實測再決定開幾個（約 10 分鐘）：

1. 只跑 1 個 seed，記下 log 裡的 `ms/step`（例如 130 ms）。
2. 再開第 2 個視窗跑另一個 seed，看兩邊的 `ms/step`：
   - 只慢一點（例如 150 ms）→ 同時跑有效，可以再加一個，重複這一步。
   - 慢了將近一倍（例如 260 ms）→ GPU 已經滿了，同時跑沒有好處，改回依序跑。
3. 用 `nvidia-smi` 看 GPU 使用率、`htop` 看 CPU：單一程序就接近 100% 的資源，多開幫助不大。

一般來說，supervised 每步只有 64 張圖、GPU 吃不滿，同時跑 5 個 seed 通常能省下不少時間；
FixMatch 每步 512 張圖、GPU 比較忙，同時跑 2–3 個比較可能有效。

**多台機器（ds01–ds10，家目錄共用）：一台一個 seed（最快）**

不同機器不共用 GPU / CPU，一台跑一個 seed 就不會互相拖慢。家目錄共用，所以只要 clone 一次，所有機器的結果都直接寫進同一個 `results/`。

1. 在一台機器上 clone，並**先下載好 CIFAR-10**（多台同時下載到同一個 `data/` 可能損壞檔案）：
   ```bash
   python -c "from ssl_al.data import load_cifar10; load_cifar10()"
   ```
2. 每台先確認能用 GPU（各台架構可能不同，例如 ds04 是 ARM；在 ARM 上建的 venv 不能在 x86 上用）：
   ```bash
   ssh ds0X 'source ~/.venv/bin/activate && python -c "import torch; print(torch.cuda.is_available())"'
   ```
3. 每台各開一個 tmux、跑一個 seed，加上 `PLOT=0`（避免多台同時寫同一張圖）：
   ```bash
   ssh ds01
   cd ~/SLDL-SSL-AL && source ~/.venv/bin/activate
   tmux new -s fm0
   TRAINS=fixmatch FULL=0 PLOT=0 SEEDS="0" bash scripts/run_all.sh
   ```

| 機器 | 跑什麼 | 預估時間 |
|---|---|---|
| ds01–ds05 | FixMatch（③ ④），`SEEDS` 分別為 0–4 | 約 14 小時 |
| ds06–ds10 | Supervised（① ②），`SEEDS` 分別為 0–4；只有一台用 `FULL=1` | 約 7–10 小時 |

- 每個 seed 只能在一台機器上跑（家目錄共用，兩台跑同一個 seed 會互相覆蓋）。
- tmux 視窗只存在於啟動它的機器上，回來看要 `ssh` 到同一台再 `tmux attach`；log 則在任一台都能看：`tail -n 2 logs/*.log`。
- 全部跑完後，在任一台執行一次 `python scripts/plot_results.py`。

**加跑 4,000 和 8,000 張（只有 ① ②）**

在上面的訓練完成後執行。已完成的輪次會顯示 `[skip]`，直接從 4,000 張接著跑：

```bash
TRAINS=supervised FULL=0 SEEDS="0 1 2 3 4" bash scripts/run_all.sh \
    --budgets 250 500 1000 2000 4000 8000 --workers 4
```

- `--budgets` 要列出完整的預算，不能只寫 `4000 8000`，否則會被當成新的起始標籤數。
- 每輪實測約 21 分鐘（單獨跑一個 seed 時，supervised，2^16 步）；每個 seed 多 4 輪，約 1.5 小時。
- repo 裡的結果，250–2,000 張用 `--workers 8`（預設），4,000 和 8,000 張用 `--workers 4`。
  worker 數會改變資料增強的隨機順序，所以重跑的數字會有小幅差異；同一個標籤數下 random 和 entropy 的設定相同。

**加跑 4,000 張（③ ④，FixMatch）**

同樣要先有 250–2,000 張的結果（repo 裡已有）。每輪實測約 1.9 小時，每個 seed 多 2 輪，約 4 小時：

```bash
TRAINS=fixmatch FULL=0 PLOT=0 SEEDS="1" bash scripts/run_all.sh --budgets 250 500 1000 2000 4000
```

repo 裡的 `predictions.npz` 已包含挑圖需要的機率，不需要模型權重就能接著跑。

### 2. 取得結果並畫圖

```bash
python scripts/plot_results.py     # -> results/figures/learning_curves.png, gains.png, query_classes.png, summary.md（不進 git）
```

在 ds04 上 commit `results/`（`.pt` 權重已被 `.gitignore` 排除）並 push，或用
`scp -r ds04:~/SLDL-SSL-AL/results ./` 複製回自己電腦。

### 3. Demo notebook（Jupyter Lab，7 分鐘）

```bash
jupyter lab demo_ssl_al.ipynb
```

Notebook **只讀 `results/` 的紀錄，不會重新訓練**，CPU 幾十秒內跑完：
問題與 2×2 → 起始 250 張 → 兩個旋鈕的程式（FixMatch loss、entropy 分數）→ 學習曲線 →
2×2 表格與「SSL / AL 各自的貢獻」→ AL 挑了哪些圖 → 與論文比較與結論。

## 每一輪輸出的檔案

| 檔案 | 內容 | 進 git？ |
|---|---|---|
| `final.json` | 測試準確率、標籤數、有標籤資料的類別分布、訓練時間、超參數 | ✅ |
| `predictions.npz` | EMA 模型對 test 與全部 50,000 張 train 的機率（float16），下一輪挑圖用 | ✅ |
| `train_log.csv` / `eval_log.csv` | loss、mask rate、偽標籤正確率 / 測試準確率 | ✅ |
| `<cell>/curve.csv`、`queries.jsonl`、`queried.npz` | 學習曲線、每輪挑到的類別與模型錯誤率、挑到的 index | ✅ |
| `model_ema.pt` | 最終 EMA 權重 | ❌ |

## 和論文比較

| 來源 | 方法 | 標籤數 | 測試準確率 |
|---|---|---|---|
| FixMatch 論文（Sohn et al., 2020, Table 2，2^20 步，5 folds） | FixMatch (RA) | 250 | 94.93 ± 0.65% |
| FixMatch 論文 | FixMatch (RA) | 4,000 | 95.74 ± 0.05% |
| Demo 1（2^16 步，seed 0） | Supervised / FixMatch | 250 | 43.73% / 90.20% |
| 本 repo（2^16 步，5 seeds） | ① ② Supervised | 250–8,000 | 見下方 Results |
| 本 repo（2^16 步，5 seeds） | ③ FixMatch + Random | 250 / 2,000 | 90.29 ± 1.49% / 93.32 ± 0.25% |
| 本 repo（2^16 步，只有 seed 1、4） | ③ FixMatch + Random | 4,000 | 93.49%（平均） |

本 repo 第 0 輪的 ③④ 用的是和 Demo 1 相同的 250 張、相同的設定，應該接近 Demo 1 的 90.2%
（資料載入的隨機順序不同，不會完全一樣）。步數只有論文的 1/16，所以會比論文低幾個百分點。

相關論文（SSL 與 AL 結合）：
- Sohn et al., "FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence" (NeurIPS 2020)
- Lewis and Gale, "A Sequential Algorithm for Training Text Classifiers" (SIGIR 1994)，uncertainty sampling
- Mittal et al., "Parting with Illusions about Deep Active Learning" (arXiv 2019)
- Siméoni et al., "Rethinking deep active learning: Using unlabeled data at model training" (ICPR 2020)
- Gao et al., "Consistency-Based Semi-supervised Active Learning: Towards Minimizing Labeling Cost" (ECCV 2020)

## Results

### ① ② Supervised：random 與 entropy

測試準確率（%），5 個 seed（0–4）的平均 ± 標準差。差距是同一個 seed 的 entropy − random（百分點），
p 值來自配對 t 檢定（未做多重比較校正）。

| 標籤數 | ① Random | ② Entropy | 差距 | entropy 較高的 seed | p |
|---|---|---|---|---|---|
| 250 | 41.43 ± 2.66 | （共用同一個模型） | – | – | – |
| 500 | 52.12 ± 1.34 | 46.70 ± 6.55 | −5.42 ± 6.83 | 1/5 | 0.15 |
| 1,000 | 64.24 ± 2.00 | 63.73 ± 1.58 | −0.51 ± 1.81 | 2/5 | 0.56 |
| 2,000 | 75.70 ± 0.70 | 75.59 ± 2.90 | −0.11 ± 3.07 | 4/5 | 0.94 |
| 4,000 | 82.21 ± 0.54 | 83.92 ± 0.85 | +1.71 ± 1.00 | 5/5 | 0.02 |
| 8,000 | 86.83 ± 0.28 | 89.76 ± 0.22 | +2.93 ± 0.45 | 5/5 | 0.0001 |

上限：supervised 用全部 50,000 張標籤為 94.30%（seed 0）。

- **標籤少時（500–2,000 張），看不出 entropy 比 random 好。** 500 張時平均較低，主要來自 seed 0 和 seed 3
  （約 39.5%），差異未達統計顯著。250 張的模型挑出的圖有 83–87% 是它自己判斷錯的，類別也不平均，
  和 active learning 的冷啟動（cold start）現象一致。
- **標籤夠多時（4,000 張以上），entropy 在 5 個 seed 都較好。** 8,000 張的差距很明確；
  4,000 張在校正 5 次比較後（Bonferroni）p 約 0.09，證據較弱。

### 完整的 2×2（250–2,000 張，5 個 seed）

測試準確率（%），平均 ± 標準差：

| 標籤數 | ① Sup + Random | ② Sup + Entropy | ③ FixMatch + Random | ④ FixMatch + Entropy |
|---|---|---|---|---|
| 250 | 41.43 ± 2.66 | 同 ① | 90.29 ± 1.49 | 同 ③ |
| 500 | 52.12 ± 1.34 | 46.70 ± 6.55 | **92.31 ± 0.21** | 90.82 ± 1.35 |
| 1,000 | 64.24 ± 2.00 | 63.73 ± 1.58 | **92.87 ± 0.20** | 91.49 ± 0.83 |
| 2,000 | 75.70 ± 0.70 | 75.59 ± 2.90 | **93.32 ± 0.25** | 92.13 ± 0.11 |

兩個因素各自的影響（百分點，同一個 seed 相減；p 值為配對 t 檢定，未校正）：

| 標籤數 | SSL，random 挑圖（③ − ①） | SSL，entropy 挑圖（④ − ②） | 挑圖，Supervised（② − ①） | 挑圖，FixMatch（④ − ③） | ④ − ③ 的 p |
|---|---|---|---|---|---|
| 250 | +48.86 ± 2.76 | 同左 | – | – | – |
| 500 | +40.20 ± 1.45 | +44.12 ± 5.76 | −5.42 ± 6.83 | −1.50 ± 1.47 | 0.09 |
| 1,000 | +28.62 ± 1.92 | +27.76 ± 2.38 | −0.51 ± 1.81 | −1.37 ± 0.90 | 0.03 |
| 2,000 | +17.62 ± 0.90 | +16.54 ± 2.93 | −0.11 ± 3.07 | −1.18 ± 0.27 | 0.0006 |

- **SSL 的影響遠大於挑圖。** FixMatch 帶來約 17–49 個百分點（全部 p < 0.001），標籤越少幫助越大。
- **FixMatch 下 entropy 比 random 差。** 3 個標籤數 × 5 個 seed，15 次比較 entropy 都較低。
  校正 3 次比較後（Bonferroni），只有 2,000 張仍然顯著。
- **沒有看到兩者疊加的加成。** 「挑圖的影響」在兩種訓練方法之間的差異都不顯著（p = 0.21、0.42、0.49）；
  seed 之間變動大，所以這只表示沒有證據，不表示一定沒有。
- Entropy 挑的圖類別很不平均：seed 0、1、4 標到 2,000 張時，貓平均 433 張、汽車 80 張（random 每類約 200 張）。
  這可能是 ④ 較差的原因之一，但沒有做對照實驗驗證。

### FixMatch 4,000 張（初步結果，只有 seed 1 和 4）

| seed | ① Sup + Random | ② Sup + Entropy | ③ FixMatch + Random | ④ FixMatch + Entropy | ② − ① | ④ − ③ |
|---|---|---|---|---|---|---|
| 1 | 82.23 | 84.84 | 93.68 | 92.83 | +2.61 | −0.85 |
| 4 | 81.49 | 84.43 | 93.31 | 92.76 | +2.94 | −0.55 |

entropy 在 supervised 有幫助，在 FixMatch 仍然較差，但只有 2 個 seed，不能當成結論。
這兩個 seed 也剛好是 supervised + entropy 進步最多的兩個；5 個 seed 的平均是 +1.71（見上表）。
`plot_results.py` 畫的 4,000 張 FixMatch 點同樣只有這 2 個 seed，和其他點不能直接比較。

完整表格與圖：執行 `python scripts/plot_results.py`，輸出在 `results/figures/`。
