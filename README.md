# llm-text2sql-qlora：用 QLoRA 把小型 LLM 微調成 Text-to-SQL 模型

> Fine-tuning a small instruct LLM with QLoRA to turn natural-language questions into SQLite queries.

[![CI](https://github.com/Ninepin123/llm-text2sql-qlora/actions/workflows/ci.yml/badge.svg)](https://github.com/Ninepin123/llm-text2sql-qlora/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## 重點成果

| | |
|---|---|
| 任務 | 給資料表綱要（`CREATE TABLE`）與自然語言問題，產生 SQLite 查詢 |
| 模型 | Qwen2.5-1.5B-Instruct + QLoRA（4-bit NF4，只訓練 2.04% 參數） |
| 硬體 | 一張 **4 GB** 筆電 GPU（RTX 3050 Ti），訓練 22.5 分鐘、峰值記憶體 3.19 GB |
| 結果 | 執行準確率 **48.3% → 82.0%（+33.7 個百分點）**，exact match 33.4% → 71.6% |
| 評估 | 自建「合成資料庫執行比對」：把預測與標準答案丟進同一個隨機填值的 SQLite 資料庫比較結果，而不是只比字串 |

**我做了什麼**：完整的 QLoRA 微調管線（資料切分 → 基準評估 → 微調 → 評估 → 報告）、test-suite 式的執行準確率評估器（純 Python，sqlite3 + sqlglot，有單元測試）、誤差分析（區分「真的學會寫 SQL」與「學會資料集慣例」），以及 adapter 合併 / Ollama Modelfile 匯出與 Gradio demo。

## 專案目標

本專案示範如何以 **QLoRA**(4-bit NF4 量化 + LoRA 低秩適配器)微調小型指令模型
(如 Qwen2.5-Instruct 系列),將自然語言問題搭配資料庫綱要(schema)轉換成
SQLite 查詢,並以嚴謹的「微調前 vs. 微調後」對照實驗量化成效:

- **精確匹配(Exact Match)**:正規化後的字串比對。
- **可執行率(Executable)**:預測的 SQL 能否在綱要上成功執行。
- **執行準確率(Execution Accuracy)**:採 test-suite 式合成資料庫
  (Zhong et al., 2020 的精神),比較預測與標準答案的查詢結果是否一致。

整條管線以單一指令 `python -m text2sql.pipeline --config configs/<name>.yaml`
完成:資料準備 → 基礎模型評估 → QLoRA 微調 → 微調後評估 → 結果報告。

## 架構

```mermaid
flowchart LR
    A["HF 資料集<br/>b-mc2/sql-create-context"] --> B["data.py<br/>固定種子切分 train/val/test"]
    B --> C["evaluate.py<br/>基礎模型評估 (base)"]
    B --> D["train.py<br/>TRL SFTTrainer + QLoRA<br/>(completion-only loss)"]
    D --> E["evaluate.py<br/>微調後評估 (adapter)"]
    C --> F["sql_eval.py<br/>exact / executable / execution match"]
    E --> F
    F --> G["report.py<br/>results.md + 圖表"]
    D --> H["export.py<br/>合併權重 / Modelfile / GGUF 指引"]
    G --> I["app/app.py<br/>Gradio 互動示範"]
```

## 資料集

- [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context)
  (約 7.8 萬筆,單一 `train` 切分)。
- 欄位:`question`(自然語言問題)、`context`(一或多個 `CREATE TABLE` 綱要)、
  `answer`(標準 SQL)。
- 以固定隨機種子洗牌後切出 **test → val → train**,結果寫入
  `data/processed/<run_name>/{train,val,test}.jsonl`,切分完全可重現。
- 提示詞(prompt)在訓練、評估與展示間共用同一份格式
  (`data.build_prompt_messages`),訓練時採 TRL 的對話式
  prompt-completion 格式,**loss 只計算在 assistant 回覆上**。

## 方法

- **模型**:Qwen2.5-0.5B/1.5B/3B-Instruct(依 `configs/` 而定)。
- **量化**:`bitsandbytes` 4-bit NF4 + double quantization,RTX 3050 Ti(4 GB)
  也能微調 1.5B 模型;運算精度自動選擇 bf16(Ampere 以上)或 fp16(T4)。
- **LoRA**:`target_modules="all-linear"`、rank/alpha/dropout 見各 config,
  僅訓練少量參數即可收斂。
- **訓練**:TRL `SFTTrainer`、gradient checkpointing(`use_reentrant=False`)、
  cosine 排程、週期性在驗證集上評估、只存最終 adapter。
- **評估**:貪婪解碼(greedy)批次生成,`sql_eval.py` 為純 Python
  (sqlite3 + sqlglot)實作,可離線快速評分;執行準確率會替每筆樣本建立
  多個合成資料庫(從預測與標準答案擷取字面值,以約 0.5 的機率填入欄位),
  並以多集合(multiset)比對查詢結果;gold 查詢本身失敗者不計入分母。

## 專案結構

```text
llm-text2sql-qlora/
├── configs/                 # smoke / local / kaggle 三組 YAML 設定
├── src/text2sql/
│   ├── config.py            # dataclass + YAML 載入與驗證
│   ├── data.py              # 資料下載、切分、prompt 唯一來源
│   ├── modeling.py          # 量化載入模型 / tokenizer / adapter
│   ├── train.py             # QLoRA 微調 (SFTTrainer)
│   ├── sql_eval.py          # 純 Python 評分 (sqlite3 + sqlglot)
│   ├── evaluate.py          # 批次生成 + 評分 + 輸出預測
│   ├── report.py            # results.md 與比較圖表
│   ├── pipeline.py          # 一鍵端到端編排 (可 --steps / --force)
│   └── export.py            # 合併 adapter、Modelfile、GGUF 指引
├── app/app.py               # Gradio 互動展示
├── notebooks/kaggle_runner.ipynb
├── tests/                   # pytest 單元測試 (離線、CPU)
└── .github/workflows/ci.yml # ruff + pytest
```

## 如何執行

### 環境需求

- Python 3.10 以上、支援 CUDA 的 GPU(4 GB VRAM 即可跑 `smoke` 與 `local`)。
- 安裝:

```powershell
git clone https://github.com/Ninepin123/llm-text2sql-qlora.git
cd llm-text2sql-qlora
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU 版 PyTorch（QLoRA 需要 CUDA）
pip install -e ".[dev,app]"
```

### Windows PowerShell(4 GB 筆電)

```powershell
# 1) 冒煙測試:幾分鐘內跑完端到端管線(0.5B 模型)
python -m text2sql.pipeline --config configs/smoke.yaml

# 2) 正式 run:Qwen2.5-1.5B,4 GB 筆電上整條管線約 30 分鐘(訓練 22 分鐘)
python -m text2sql.pipeline --config configs/local.yaml

# 只跑其中幾個步驟 / 強制重跑
python -m text2sql.pipeline --config configs/local.yaml --steps data,eval_base
python -m text2sql.pipeline --config configs/local.yaml --steps report --force
```

### Kaggle(T4 16 GB)

開啟 GPU 環境後執行 `notebooks/kaggle_runner.ipynb`,或手動:

```bash
!git clone https://github.com/Ninepin123/llm-text2sql-qlora.git
%cd llm-text2sql-qlora
!pip install -q -e .
!python -m text2sql.pipeline --config configs/kaggle.yaml
```

### 其他指令

```powershell
# 單獨評估某一變體(基礎或微調後),可限制筆數
python -m text2sql.evaluate --config configs/smoke.yaml --variant finetuned --limit 50

# 合併 adapter 成完整權重並取得 Ollama / GGUF 指引
python -m text2sql.export --config configs/local.yaml

# Gradio 互動展示(可用 --adapter 指定微調後的 adapter)
python app/app.py --adapter outputs/local-qwen2.5-1.5b/adapter

# 測試與 lint
python -m pytest -q
python -m ruff check .
```

### 輸出位置

- `outputs/<run_name>/`:大型產物(adapter、合併權重、完整預測)。
- `reports/<run_name>/`:可提交至 Git 的小檔案(`metrics_*.json`、
  前 50 筆預測樣本、`loss_curve.png`、`metrics_comparison.png`、
  `train_summary.json`、`results.md`)。

## 實驗結果

以下數字來自 `configs/local.yaml` 在 RTX 3050 Ti（4 GB）上的實際執行：Qwen2.5-1.5B-Instruct、6,000 筆訓練資料、1 個 epoch（375 步），
在固定種子切出的 **500 筆測試集**上評估（其中 11 筆的標準答案本身無法執行，例如資料集把 `22,449` 誤轉成 `22 OFFSET 449`，依設計排除在執行準確率分母之外）。
完整報告見 [`reports/local-qwen2.5-1.5b/results.md`](reports/local-qwen2.5-1.5b/results.md)。

| 指標 | base | QLoRA 微調後 | 變化 |
|---|---:|---:|---:|
| Exact match（正規化字串比對） | 33.4% | **71.6%** | +38.2 |
| 可執行率 | 95.4% | 97.4% | +2.0 |
| **執行準確率**（合成資料庫結果比對） | 48.3% | **82.0%** | **+33.7** |

![metrics](reports/local-qwen2.5-1.5b/metrics_comparison.png)

| 訓練成本 | 數值 |
|---|---|
| 可訓練參數（LoRA r=16，所有線性層） | 18.5 M（**2.04%**） |
| 訓練時間 | 22.5 分鐘（1,350 秒） |
| 峰值 GPU 記憶體 | 3.19 GB |
| 最終 train / eval loss | 0.043 / 0.042 |

![loss](reports/local-qwen2.5-1.5b/loss_curve.png)

### 誤差分析：模型到底學到了什麼？

逐筆比對 489 筆可評估的題目，微調**修正了 182 題、弄壞了 17 題**。把修正的題目分類後發現：

- **82 題（45%）只是「資料集慣例」的差異**：例如字串大小寫（這份資料集源自 WikiSQL，很多表格的值是小寫，`"ed cody"` 而不是 `'Ed Cody'`）、數字要不要加引號（`round > 10` vs `round > '10'`）、多餘的 `DISTINCT`。SQLite 的字串比較區分大小寫，所以這些在執行時確實會查錯，但它們屬於「學會資料的寫法」，不是「學會 SQL」。
- 若把這類慣例差異也算成正確，base 模型的準確率是 66.5%，微調後是 83.4%——**排除慣例因素後，真正的語意進步約 +17 個百分點**。
- 剩下的錯誤多半是題意本身有歧義（`week 4` 該寫成 `4` 還是 `"week 4"`）、多表 JOIN 方向寫反，或標準答案本身有雜訊。

開發過程中，這個評估器也抓出一個值得一提的 bug：最初的 exact match 正規化會連字串常數的大小寫一起忽略，導致 `"Vestal"` 與 `"vestal"` 被判為相同，**高估 exact match**；而執行比對正確地判它們不同。修正後兩個指標才一致（見 `tests/test_sql_eval.py`）。
