# AI 赋能智慧教育 · 题目难度预测（Question Difficulty Prediction）

本项目是“AI + 教育”方向的课程项目：基于 **PyTorch**，输入题目文本（可附选项/上下文），自动预测题目难度（0–1 难度分或有序难度等级）。项目完成了从**数据下载与清洗、模型复现与改进、多数据集对比实验、本地 GPU/CPU 训练流程**到 **Streamlit Web 系统**的完整闭环。

核心思路是“**现有代码复现/改进 + Web 端展示**”：

- 复现参考仓库 `karin0018/Question-Difficulty-Prediction`（与 `RandolphVI/Question-Difficulty-Prediction` 同源，Apache-2.0）中的 **Bi-LSTM + Attention** 思想（TARNN/TACNN 系列），但使用现代 PyTorch 2.x 重新实现，不依赖 TensorFlow 1.x / torchtext / 旧版 word2vec；
- 在 Bi-LSTM + Attention 基础上引入 **CORAL 有序分类**、**Transformer 微调**（中文 BERT / 英文 DistilBERT）、**多随机种子集成**与**输入模式消融**；
- 在三个公开数据集（中文 DT-QDC、英文 RACE++、英文 QDIFF Science QA）上进行对比实验；
- 使用 **Streamlit** 提供单题预测、批量预测、注意力可视化与实验看板；
- 正式实验在**本地 GPU / CPU** 上运行（当前机器：NVIDIA GeForce RTX 4060 Laptop 8GB + Intel i7-14650HX + 31.7 GB 内存；无 CUDA 时自动回退 CPU），提供环境检查、分阶段训练、断点续训、进度查看与结果汇总的一键本地脚本。

> 数据集许可说明：DT-QDC、RACE、RACE-C、QDIFF 数据仅限研究/教育用途且不允许再分发。本仓库**不包含真实数据集原始数据**，仅包含下载/清洗脚本与合成的 `data/sample.csv`（30 条合成样例，用于格式演示与冒烟测试）。原始数据仅保存在本地 `data/raw/` 与 `data/processed/`（均已 gitignore），仅限课程研究用途，不要公开分享或提交到公开仓库。

---

## 目录结构

```
item/
├── AGENTS.md / request.md
├── README.md                       # 本文件
├── requirements.txt                # 本地完整依赖（Python 3.10.11 venv，pip freeze 整理）
├── .gitignore                      # 必须包含 *.pyc、data/、__pycache__/
├── .streamlit/config.toml          # Streamlit 本地配置（关闭使用统计）
├── app.py                          # Streamlit Web 系统入口
├── train.py                        # 统一训练/评估脚本（baseline + 神经网络）
├── utils.py                        # 缓存目录、tokenizer、指标、绘图、IO 等工具
├── inference.py                    # 模型发现与推理（Web 复用）
├── models/
│   ├── __init__.py                 # 模型注册表
│   ├── bilstm_attn.py              # Bi-LSTM（+ masked additive attention）
│   ├── ordinal.py                  # CORAL 有序分类损失/预测/概率
│   └── transformer_model.py        # BERT/DistilBERT 等 Transformer 封装与 tokenize
├── data_pipeline/
│   ├── __init__.py
│   ├── registry.py                 # 数据集元信息/许可/引用
│   └── preprocess.py               # 下载、清洗、统一格式、加载
├── data/
│   ├── sample.csv                  # 30 条合成样例（仓库跟踪）
│   ├── raw/                        # 原始数据（gitignored）
│   └── processed/                  # 统一格式数据（gitignored）
├── scripts/
│   ├── make_sample.py              # 生成合成 sample.csv
│   ├── download_data.py            # 下载原始数据（仅项目目录内）
│   ├── prepare_data.py             # 转统一 CSV 与 meta.json
│   ├── eda.py                      # EDA 报告
│   ├── run_experiments.py          # 预定义实验矩阵（支持跳过/续训，单 run 失败不阻塞其余 run）
│   ├── local_env.py                # 本地环境检查 + 项目内安装 CUDA 版 PyTorch（缓存留在项目内）
│   ├── run_local.py                # 本地训练一键入口（GPU/CPU、分阶段、日志、防休眠、可选汇总）
│   ├── train_status.py             # 读取 runs/ 打印各阶段 completed/in_progress/pending 进度
│   ├── build_results.py            # 汇总表、Seed 集成、Loss 图，并更新 README
│   └── pack_outputs.py             # 实验输出轻量打包（备份/提交用，可选）
├── docs/
│   ├── plan.md                     # 项目计划与实验设计
│   └── LOCAL_TRAIN_GUIDE.md        # 本地 GPU/CPU 训练详细操作手册
├── saved_models/                   # 本地演示权重
├── results/                        # 实验结果、汇总表、图表
└── tests/
    └── test_pipeline.py            # pytest 冒烟/单元测试
```

> `.gitignore` 按任务要求包含 `*.pyc`、`data/`、`__pycache__/`。`data/` 忽略后 `data/sample.csv` 需用 `git add -f data/sample.csv` 强制跟踪（已随项目本地保留）。

---

## 数据集

| 数据集 | 语言 / 领域 | 规模（train / val / test） | 标签 | 链接 |
|---|---|---|---|---|
| **DT-QDC** | 中文，驾考理论题 | 11,944 / 1,493 / 1,496（共 14,933） | `wrongRate` ∈ [0,1] 连续难度（真实作答错误率）；`difficulty` 1–5 等级 | GitHub: <https://github.com/wusj18/DT-QDC>；论文: <https://aclanthology.org/2020.coling-main.569/> |
| **RACE++**（RACE + RACE-C） | 英文，阅读理解选择题 | 100,568 / 5,599 / 5,642（共 111,809；文献清洗后口径约 10.6 万） | 3 个有序等级：middle school=0 / high school=1 / college=2 | RACE: <https://huggingface.co/datasets/ehovy/race>（原站 <https://www.cs.cmu.edu/~glai1/data/race/>）；RACE-C: <https://huggingface.co/datasets/tasksource/race-c>（<https://github.com/mrcdata/race-c>） |
| **QDIFF Science QA（QA-data）** | 英文，科学问答 | 2,768 / 308 / 342（共 3,142） | `DifficultyFromAnswerer`：easy / medium / hard | GitHub: <https://github.com/VenkteshV/QDIFF_AIED_2022>；论文: <https://arxiv.org/abs/2207.01494> |
| **Sample（合成）** | 中英混合 | 18 / 6 / 6（共 30） | 合成 0–1 分数 + 3 级（easy/medium/hard） | 本仓库 `data/sample.csv`（`scripts/make_sample.py` 生成） |

**数据许可与引用**

- DT-QDC：仅限非商业研究用途，禁止复制、再分发或商用（见原仓库 DATASET AGREEMENT）；引用：Sijin Wu et al., *DT-QDC: A Dataset for Question Comprehension in Online Test*, COLING 2020。
- RACE：仅限非商业研究用途（见 CMU 原站说明）；引用：Guokun Lai et al., *RACE: Large-scale ReAding Comprehension Dataset From Examinations*, EMNLP 2017。
- RACE-C：遵循原数据集研究用途条款；引用：Yichan Liang et al., *A New Multi-choice Reading Comprehension Dataset for Curriculum Learning*, ACML 2019。
- QDIFF：原仓库未声明显式 license，仅按论文/仓库引用用于研究；论文中的 45,766 条 QC-Science 并未在该仓库完整公开，本仓库使用其实际公开的 3,142 条 QA-data。引用：Venktesh V et al., *Auxiliary Task Guided Interactive Attention Model for Question Difficulty Prediction*, AIED 2022。

**统一数据格式**（`data/processed/<dataset>/{train,val,test}.csv`）：

```
id, question, options, context, label, class_label, class_name, split, source
```

- `options`：选项以 `" || "` 分隔；`context`：RACE++ 为文章，QDIFF 为参考答案（仅消融使用），DT-QDC 为空（不使用解析/作答统计，防止泄漏）。
- `label`：连续目标；DT-QDC 为真实 `wrongRate`，等级数据集为 `class_label/(K-1)`。
- `class_label`：0 开始的等级索引；`meta.json` 保存类别名、训练集各类别平均分 `class_score_centers`、阈值 `label_thresholds`、划分统计、许可与引用信息。
- 数据集统计详见 `results/eda_report.md`（可重新生成：`python scripts/eda.py`）。

**下载完整数据**（自动下载到 `data/raw/` 并生成 `data/processed/`）：

```bash
.venv/Scripts/python.exe scripts/download_data.py --datasets dtqdc racepp qdiff
# 只准备不下载（数据已存在时）：
.venv/Scripts/python.exe scripts/prepare_data.py --datasets dtqdc racepp qdiff sample
# 若访问 Hugging Face 较慢，可指定镜像：
.venv/Scripts/python.exe scripts/download_data.py --datasets racepp --hf_endpoint https://hf-mirror.com
```

> 单独下载源：DT-QDC 的 `train/val/test.json` 位于 `https://github.com/wusj18/DT-QDC/tree/master/DifClassify_data`；RACE 位于 Hugging Face `ehovy/race`（middle/high 的 train/validation/test parquet）；RACE-C 位于 `tasksource/race-c`（train/dev/test jsonl）；QDIFF 的 CSV 位于仓库根目录。

---

## 模型与方法

### 1. 任务与训练口径

| 数据集 | 原生任务 | 支持/对比任务 | 默认输入模式 |
|---|---|---|---|
| DT-QDC | 回归 `wrongRate`（0–1，MSE/BCE/Huber + sigmoid） | 5 级有序分类（CORAL） | `qo`（题干+选项） |
| RACE++ | 3 级分类（CrossEntropy） | 3 级有序分类（CORAL） | `qoc`（题干+选项+文章，截断到 256 token） |
| QDIFF | 3 级分类（CrossEntropy） | 3 级有序分类（CORAL） | `q`（仅题干） |
| Sample | 回归（冒烟） | 分类 / 有序 | `qo` |

RACE++ 默认对训练集按类别平衡下采样到最小类样本量（约 38,106 条），验证/测试保持官方全量。

### 2. 模型

- **Mean / Majority**：均值回归 / 多数类分类下界基线。
- **TF-IDF + Ridge / LogisticRegression**：使用与 Bi-LSTM 相同的中英混合 tokenizer（英文词、中文单字、`[sep]`），1–2gram，`max_features=30000`，`sublinear_tf=True`；`Ridge(alpha=1)` 做回归，`LogisticRegression(class_weight='balanced')` 做分类/有序基线。与神经网络输入一致，TF-IDF 输入也截断到该数据集的 `max_len` 个 token（如 RACE++ 为 256），既保证对比公平，也避免全量长文章 + bigram 在本地 CPU/内存上造成峰值。
- **Bi-LSTM**：Embedding（128 维，训练集词表 30k，min_freq=2）+ 2 层双向 LSTM（hidden=128）+ masked mean/max pooling + MLP；使用 `pack_padded_sequence` 消除右侧 padding 对反向 LSTM 状态的影响，训练/推理保持一致。
- **Bi-LSTM + Attention（核心复现）**：在 Bi-LSTM 输出上使用 masked additive attention（`Linear→Tanh→Linear→softmax`），注意力上下文与 mean/max 池化拼接后经两层 MLP 输出；支持回归（1 logit + sigmoid）、分类（K logits）、CORAL 有序（K−1 logits）。
- **CORAL 有序分类（改进）**：把 K 级标签分解为 K−1 个累计二分类目标 `target_j = 1[y > j]`，使用 `BCEWithLogitsLoss`；预测等级为 `sum(sigmoid(logit) > 0.5)`。近似类别概率由边界概率差分并归一化，用于展示与 Seed 集成。
- **Transformer 微调（改进）**：`AutoTokenizer` + `AutoModel` + masked mean pooling + dropout + 线性任务头；中文默认 `bert-base-chinese`，英文默认 `distilbert-base-uncased`；支持 `--encoder_name` 替换（如 `hfl/rbt3`）。
- **Seed 集成**：同配置多个 seed 由 `scripts/build_results.py` 汇总：回归平均预测分数；分类平均类别概率后取 argmax；有序（CORAL）平均累计边界概率、单调化后按 0.5 阈值计数；再用平均后的概率矩阵计算期望难度分。

### 3. 评价指标

- 回归（0–1）：RMSE、MAE、Pearson、Spearman、R²；另把预测分数按 `label_thresholds` 映射到等级，报告 `level_accuracy / level_macro_f1 / level_qwk` 等。
- 分类 / 有序分类：Accuracy、Macro-F1、Weighted-F1、QWK、Balanced Accuracy、Ordinal MAE；另报告预测映射分数与真实 `label` 的 `score_mae / score_rmse`。
- 主模型使用 3 个随机种子（42/43/44）报告 mean ± std，并生成 Seed 集成结果。

### 4. 训练细节

- 优化器 AdamW；线性 warmup（10%）+ 线性衰减（按 step）；梯度裁剪 1.0；CUDA 自动混合精度（AMP fp16；AMP 下 attention 的 masking/softmax 与回归/分类/有序损失均在 float32 计算，避免 fp16 溢出）；早停 patience=5。
- 默认：Bi-LSTM lr=1e-3 / dropout=0.3 / epochs 12（RACE++ 8）；Transformer lr=2e-5 / dropout=0.1 / epochs 4（RACE++ 3、QDIFF 5）；详见 `docs/plan.md`。
- 每 epoch 结束原子保存 `checkpoint.pt`（模型/优化器/调度器/AMP scaler/epoch/best/best epoch 的 val_metrics/历史/早停计数/RNG 随机数状态；**含 Transformer，默认开启**）与最优 `best_model.pt`；`history.csv`、`loss_curve.png`、最终 `metrics.json`/`predictions_test.csv`/`model_card.json` 也采用临时文件原子替换；全部产物写完后最后写入 `_SUCCESS.json` 完成标记。支持 `--resume` 断点续训（`--no-save_full_checkpoint` 可关闭但会失去断线续训能力，不推荐）：若训练已因早停结束，续训会跳过剩余 epoch 直接补做测试评估；最终 `metrics.json` 的 `best_epoch`/`val_metrics` 始终以实际加载的 `best_model.pt` 为准。Transformer run 完全成功（已写 `_SUCCESS.json`）后会自动删除大体积 optimizer `checkpoint.pt` 以节省磁盘空间（`best_model.pt` 与结果保留；`--keep_final_checkpoint` 可保留），中断中的 run 不会删除。
- 缓存全部重定向到项目内 `.cache/`（HF、Matplotlib、Torch、pip 缓存与临时目录），不污染全局环境。

---

## 快速开始（本地）

### 1. 创建项目内虚拟环境并安装依赖

需要 **Python 3.10.11**（本项目在项目目录内创建 `.venv`，不使用全局环境）：

```bash
cd D:/desktop/item
py -3.10 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip setuptools wheel
# 1) 先安装项目依赖（若 .venv 已存在可跳过）
.venv/Scripts/python.exe -m pip install -r requirements.txt
# 2) 本地 NVIDIA GPU 训练：把 CUDA 版 PyTorch 安装到项目 .venv（下载约 2 GB）
.venv/Scripts/python.exe scripts/local_env.py --install_cuda
# 3) 检查 GPU 是否可用（输出 CUDA 可用: True / GPU 型号 / 显存）
.venv/Scripts/python.exe scripts/local_env.py
# 如安装 CPU 版 torch（无 GPU 或仅做冒烟）：
#   .venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

> Linux / macOS 请把 `.venv/Scripts/python.exe` 换为 `.venv/bin/python`。  
> `requirements.txt` 中 torch 行放宽为 `torch>=2.2,<3`，避免带 `+cpu/+cu130` 本地版本号在不同平台无法解析；CUDA 版由 `scripts/local_env.py --install_cuda` 单独安装到项目 `.venv`（缓存/临时文件都在项目 `.cache/` 内）。

### 2. 生成合成样例（如尚未生成）

```bash
.venv/Scripts/python.exe scripts/make_sample.py
.venv/Scripts/python.exe scripts/prepare_data.py --datasets sample
```

### 3. 下载并准备真实数据集

```bash
.venv/Scripts/python.exe scripts/download_data.py --datasets dtqdc racepp qdiff
# 生成 data/processed/{dtqdc,racepp,qdiff}/{train,val,test}.csv 与 meta.json
```

### 4. 快速验证（小样本，CPU 数十秒）

```bash
.venv/Scripts/python.exe train.py --dataset sample --model bilstm_attn --task regression --epochs 3 --out_dir saved_models/demo
.venv/Scripts/python.exe -m pytest -q tests/test_pipeline.py
```

### 5. 正式训练命令示例

```bash
# DT-QDC：Bi-LSTM + Attention 回归（0–1）
.venv/Scripts/python.exe train.py --dataset dtqdc --model bilstm_attn --task regression --seed 42 \
  --out_dir results/runs/dtqdc_bilstm_attn_regression_qo_seed42

# DT-QDC：5 级 CORAL 有序分类改进
.venv/Scripts/python.exe train.py --dataset dtqdc --model bilstm_attn --task ordinal --seed 42 \
  --out_dir results/runs/dtqdc_bilstm_attn_ordinal_qo_seed42

# RACE++：分类基线 / CORAL 改进
.venv/Scripts/python.exe train.py --dataset racepp --model bilstm_attn --task classification --seed 42 \
  --out_dir results/runs/racepp_bilstm_attn_classification_qoc_seed42
.venv/Scripts/python.exe train.py --dataset racepp --model bilstm_attn --task ordinal --seed 42 \
  --out_dir results/runs/racepp_bilstm_attn_ordinal_qoc_seed42

# QDIFF：分类 / CORAL
.venv/Scripts/python.exe train.py --dataset qdiff --model bilstm_attn --task classification --seed 42 \
  --out_dir results/runs/qdiff_bilstm_attn_classification_q_seed42
.venv/Scripts/python.exe train.py --dataset qdiff --model bilstm_attn --task ordinal --seed 42 \
  --out_dir results/runs/qdiff_bilstm_attn_ordinal_q_seed42

# Transformer 微调（中文 BERT / 英文 DistilBERT）
.venv/Scripts/python.exe train.py --dataset dtqdc --model transformer --task regression --encoder_name bert-base-chinese --seed 42 \
  --out_dir results/runs/dtqdc_transformer_regression_qo_seed42
.venv/Scripts/python.exe train.py --dataset racepp --model transformer --task ordinal --encoder_name distilbert-base-uncased --seed 42 \
  --out_dir results/runs/racepp_transformer_ordinal_qoc_seed42

# 断点续训（使用同一 out_dir 与相同参数）
.venv/Scripts/python.exe train.py --dataset dtqdc --model bilstm_attn --task regression --seed 42 \
  --out_dir results/runs/dtqdc_bilstm_attn_regression_qo_seed42 --resume

# 一键运行预定义实验矩阵（已完成的 run 自动跳过；不完整 run 自动续训）
.venv/Scripts/python.exe scripts/run_experiments.py --stage core --output_root results/runs
.venv/Scripts/python.exe scripts/run_experiments.py --stage improved --output_root results/runs
.venv/Scripts/python.exe scripts/run_experiments.py --stage transformer --output_root results/runs
.venv/Scripts/python.exe scripts/run_experiments.py --stage ablation --output_root results/runs
```

`train.py` 常用参数：`--dataset {dtqdc,racepp,qdiff,sample}`、`--model {mean,tfidf_ridge,tfidf_logreg,bilstm,bilstm_attn,transformer}`、`--task {regression,classification,ordinal}`、`--input_mode {q,qo,qc,qoc}`、`--seed`、`--epochs`、`--batch_size`、`--lr`、`--max_len`、`--max_samples`（冒烟）、`--balance_train/--no-balance_train`、`--resume`、`--backup_dir`、`--out_dir`。完整列表见 `python train.py -h`。

### 6. 启动 Web 系统

```bash
.venv/Scripts/python.exe -m streamlit run app.py
```

浏览器打开提示的本地地址（默认 `http://localhost:8501`）。功能：

- **单题预测**：选择模型 → 输入题干/选项/上下文 → 难度分、等级、概率/边界概率；Bi-LSTM+Attention 模型提供注意力高亮与 Top-15 权重柱状图；
- **批量预测**：下载模板 CSV，上传后批量推理并下载结果；
- **实验看板**：展示 `results/` 汇总表、Seed 集成表、Loss 曲线与数据集概览；
- **模型与数据**：模型/指标/数据集/许可/局限说明。

> 本地 `saved_models/` 内置了本地训练好的 DT-QDC 与 QDIFF 演示模型（Bi-LSTM + Attention），无需重新训练即可直接体验 Web 预测；本地正式实验（`results/runs/`）完成后，其中的 Bi-LSTM / Transformer 模型会自动出现在下拉列表中。

### 7. 生成 EDA 报告

```bash
.venv/Scripts/python.exe scripts/eda.py   # -> results/eda_report.md
```

---

## 本地 GPU / CPU 训练流程

详细操作见 [`docs/LOCAL_TRAIN_GUIDE.md`](docs/LOCAL_TRAIN_GUIDE.md)。当前机器：**NVIDIA GeForce RTX 4060 Laptop 8GB（驱动支持 CUDA 13.x）**、Intel i7-14650HX（16 核 / 24 线程）、31.7 GB 内存。

> **重要**：项目 `.venv` 初始为 CPU 版 torch（`2.14.1+cpu`），无法直接调用 GPU。请先在项目 `.venv` 内安装 CUDA 版 PyTorch（全部下载/临时文件都在项目 `.cache/` 内，不污染全局环境）：
> ```bash
> .venv/Scripts/python.exe scripts/local_env.py --install_cuda
> .venv/Scripts/python.exe scripts/local_env.py      # 确认 CUDA 可用: True 并显示 GPU 型号/显存
> ```
> 默认安装 `torch==2.14.1+cu130`（与本项目 `.venv` 当前版本一致，wheel 约 2 GB）。如该版本不可用，可传入 `--torch_spec "torch==2.11.0+cu128" --index_url https://download.pytorch.org/whl/cu128`。

### 1. 环境与数据检查

```bash
.venv/Scripts/python.exe scripts/local_env.py
# 输出 Python / CPU / 内存 / 磁盘 / torch / CUDA / GPU 显存 / transformers / data/processed 行数 / HF 缓存模型
```

- 数据已准备好（`data/processed/{dtqdc,racepp,qdiff,sample}`）；如需从 `data/raw` 重新生成：
  ```bash
  .venv/Scripts/python.exe scripts/prepare_data.py --datasets dtqdc racepp qdiff sample
  ```
- 如 `data/raw` 缺失：`.venv/Scripts/python.exe scripts/download_data.py --datasets dtqdc racepp qdiff`（支持 `HF_ENDPOINT` / `--hf_endpoint https://hf-mirror.com`）。

### 2. 分阶段本地训练（推荐）

```bash
# 分阶段执行；随时 Ctrl+C / 关机后重新运行同一命令即可自动续训
.venv/Scripts/python.exe scripts/run_local.py --stage core
.venv/Scripts/python.exe scripts/run_local.py --stage improved
.venv/Scripts/python.exe scripts/run_local.py --stage transformer
.venv/Scripts/python.exe scripts/run_local.py --stage ablation

# 一键全部 + 结束后自动汇总并更新 README
.venv/Scripts/python.exe scripts/run_local.py --stage all --finalize
```

- 默认 `--device auto`：检测到 CUDA 用 GPU，否则自动回退 CPU；`--device cuda/cpu` 可强制指定；
- 输出写入 `results/runs/`，完整训练日志写入 `results/logs/train_*.log`（同时在终端实时输出）；
- 断点续训：每个 run 每 epoch 原子保存 `checkpoint.pt`（模型/优化器/调度器/AMP scaler/最佳指标/早停计数/RNG），全部产物写完最后写 `_SUCCESS.json`；重新运行同一命令时已完成 run 自动跳过（`SKIP`），未完成 run 自动 `--resume` 从下一个 epoch 继续，最多损失当前未完成的 epoch；若早停已结束训练则续训直接补做测试评估；完成后的 Transformer run 会自动删除大体积 optimizer checkpoint 以节省磁盘（`--keep_final_checkpoint` 可保留）；
- 阶段内单个 run 失败不会阻塞其余 run（最后打印 `[summary] ... failed=N` 与 `[failed runs]`）；`--fail_fast` 可改为立即停止；
- 只跑子集/降显存：`--datasets dtqdc --models transformer --batch_size 8`；只查看将执行的命令：`--dry_run`；查看 41 个 run 列表：`scripts/run_experiments.py --stage all --list`；
- 底层脚本也可单独使用：`train.py --dataset ... --model ...`（自动选择设备，`--device cpu` 可强制 CPU）；`scripts/run_experiments.py --stage ...`（`--resume` 由脚本自动添加，`--force` 强制重跑）。
- Windows 下 `run_local.py` 默认在训练期间阻止系统休眠（`--no-keep_awake` 可关闭）。

### 3. 查看训练进度

```bash
.venv/Scripts/python.exe scripts/train_status.py            # 各阶段 completed / in_progress / pending
.venv/Scripts/python.exe scripts/train_status.py --verbose  # 同时列出 pending run 名称
```

### 4. 耗时预估（RTX 4060 Laptop 8GB，CUDA 版 PyTorch + AMP fp16）

| 阶段 | 内容（run 数） | 预计耗时 |
|---|---|---:|
| `core` | Mean / TF-IDF 基线 + 三个数据集 Bi-LSTM / Bi-LSTM+Attention（18） | 约 55–70 分钟 |
| `improved` | CORAL 有序分类（10） | 约 25–35 分钟 |
| `transformer` | 中文 BERT（DT-QDC）+ 英文 DistilBERT（RACE++ / QDIFF）（9） | 约 60–100 分钟 |
| `ablation` | 输入模式消融（4） | 约 13–17 分钟 |
| **全部** | **41 个 run** | **约 2.5–4 小时** |

> 说明：以上包含早停导致的 epoch 波动、每个 epoch 的本地 checkpoint 写入与测试评估；首次 Transformer 阶段还需下载 `bert-base-chinese`（约 0.4 GB）与 `distilbert-base-uncased`（约 0.27 GB），视网络约 2–15 分钟，网络慢时可加 `--hf_mirror`（设置 `HF_ENDPOINT=https://hf-mirror.com`）。  
> 若没有 CUDA 版 PyTorch 只能 CPU 训练：`core` 约 8–12 小时、`improved` 约 4–6 小时，Transformer 阶段约 25–40 小时以上（不推荐），因此正式训练前请先执行 `scripts/local_env.py --install_cuda`。

### 5. 汇总结果并更新 README

```bash
.venv/Scripts/python.exe scripts/build_results.py --update_readme
```

生成 `results/summary_all_runs.csv`、`summary_mean_std.csv`、`summary_table.md`、`ensemble_metrics.csv`、`ensemble_table.md`、`figures/`，并自动把结果表与 Loss 曲线填入本 README。`scripts/pack_outputs.py` 可把已完成 run 的轻量结果打包为 zip（可选，用于备份/提交）。

**依赖与兼容性**：本地 `requirements.txt` 已列出完整依赖（Python 3.10.11 + torch 2.14.1；transformers 5.x）。代码兼容 Python 3.10–3.13 与 PyTorch 2.x / transformers 4.x–5.x 稳定接口；CUDA 版 PyTorch 通过 `scripts/local_env.py --install_cuda` 安装到项目 `.venv`，不会修改全局 Python 环境。

---

## 实验设计

完整实验矩阵共 **41 个 run**（定义在 `scripts/run_experiments.py`）：

| 阶段 | 数据集 | 内容 | 数量 |
|---|---|---|---|
| `core` | DT-QDC / RACE++ / QDIFF | mean、TF-IDF（各 1 seed）；Bi-LSTM（1 seed）；Bi-LSTM+Attention（3 seeds） | 18 |
| `improved` | 三个数据集 | CORAL 有序分类：DT-QDC 5 级（TF-IDF 基线 1 + Bi-LSTM+Attn 3 seeds）；RACE++/QDIFF 3 级（Bi-LSTM+Attn 各 3 seeds） | 10 |
| `transformer` | 三个数据集 | 中文 BERT（DT-QDC 回归×2、有序×1）；DistilBERT（RACE++ 分类×1、有序×2；QDIFF 分类×2、有序×1） | 9 |
| `ablation` | 三个数据集 | 输入模式：DT-QDC `q` vs `qo`；RACE++ `q`/`qo` vs `qoc`；QDIFF `qc` vs `q` | 4 |

- 运行 `scripts/run_experiments.py --list` 可查看全部 41 个 run 名称；
- 支持 `--stage`、`--datasets`、`--models`、`--batch_size`、`--epochs`、`--max_samples` 过滤；
- 结果输出结构（每次 run）：`metrics.json`、`config.json`、`model_card.json`、`history.csv`、`loss_curve.png`、`predictions_test.csv`（含概率/边界概率）、以及 `best_model.pt` / `baseline_model.joblib` / `baseline.json`。

---

## 实验结果

> 正式结果表与 Loss 曲线由 `scripts/build_results.py --update_readme` 根据 `results/runs/*/metrics.json` 自动生成并填充到下方标记区域（多 seed 报告 mean ± std，完整数值见 `results/summary_mean_std.csv`、`results/ensemble_metrics.csv`）。

<!-- RESULTS_TABLE_START -->
> 待本地正式实验完成后运行：
> `.venv/Scripts/python.exe scripts/build_results.py --update_readme`
> 自动生成三个数据集 × 多模型对比表与 Seed 集成表。
<!-- RESULTS_TABLE_END -->

### Loss 曲线

<!-- LOSS_FIGURES_START -->
> 待本地正式实验完成后自动插入各数据集主模型的 Loss 曲线（`results/figures/*.png`）。
<!-- LOSS_FIGURES_END -->

### 本地验证结果（CPU 演示模型，单 seed，非最终多 seed 结果）

本地使用项目内 `.venv`（Python 3.10.11，CPU）训练了以下演示模型，权重已放在 `saved_models/`，可直接用于 Web 应用演示；正式多 seed / 全量模型结果以本地 GPU 实验输出为准。

| 数据集 | 任务 | 模型 | 输入 | Seed | 测试集指标 | 说明 |
|---|---|---|---|---|---|---|
| DT-QDC | 回归 0–1 | Bi-LSTM + Attention | qo | 42 | RMSE=0.1277, MAE=0.0976, Pearson=0.5470, Spearman=0.5750, R²=0.2969；Level-MacroF1=0.2486, Level-QWK=0.4198 | 12 epoch 上限，早停于 epoch 7（best epoch 2，val RMSE=0.1264），CPU 约 7.3 分钟 |
| QDIFF | 分类 | Bi-LSTM + Attention | q | 42 | Acc=0.6696, Macro-F1=0.6473, QWK=0.5411, Ord-MAE=0.4035 | 12 epochs（best epoch 7，val Macro-F1=0.6641），与另一模型并行测时约 72 秒 |
| QDIFF | 有序分类（CORAL） | Bi-LSTM + Attention | q | 42 | Acc=0.6287, Macro-F1=0.6047, QWK=0.5042, Ord-MAE=0.4474 | 早停于 epoch 11（best epoch 6，val Macro-F1=0.6838），约 67 秒 |

**本地演示模型 Loss 曲线**（完整汇总见 `results/local_demo/summary_table.md`）：

![DT-QDC local BiLSTM+Attn loss](results/local_demo/figures/bilstm_attn_regression_qo_seed42.png)

![QDIFF local BiLSTM+Attn classification loss](results/local_demo/figures/bilstm_attn_classification_q_seed42.png)

![QDIFF local BiLSTM+Attn ordinal loss](results/local_demo/figures/bilstm_attn_ordinal_q_seed42.png)

> 补充：本地同划分单 seed 对照中，DT-QDC 的强词袋基线 TF-IDF+Ridge（1–2gram）达到 RMSE=0.1187、R²=0.3930，优于单 seed Bi-LSTM+Attn；QDIFF 上 TF-IDF 分类 Acc=0.6637/Macro-F1=0.6457，与 Bi-LSTM+Attn 接近。说明短文本上词面特征基线很强，最终多模型/多 seed/Transformer/CORAL 的完整对比以本地正式结果表为准；本仓库不预设或夸大某一模型的优越性。

---

## 结果汇总与自动更新

```bash
# 汇总 results/runs 下所有 run，生成：
#   results/summary_all_runs.csv     每次 run 的完整指标
#   results/summary_mean_std.csv     按 (dataset, task, model, input_mode) 聚合的 mean/std
#   results/summary_table.md         Markdown 对比表
#   results/ensemble_metrics.csv     多 seed 集成指标
#   results/ensemble_table.md        Seed 集成表
#   results/figures/*.png            各 run 的 loss 曲线
# 同时更新 README.md 中 RESULTS_TABLE / LOSS_FIGURES 标记区域
.venv/Scripts/python.exe scripts/build_results.py --update_readme
```

`scripts/pack_outputs.py` 用于把已完成 run 的轻量结果打包为 zip（默认只带 ≤90MB 的 `best_model.pt`，跳过完整 checkpoint 与大型 Transformer 权重；可用 `--max_model_mb` 或 `--include_transformer_models` 调整），可用于备份/提交。

---

## 常见问题

**1. 下载 Hugging Face 数据集/模型失败或很慢？**
- 下载数据集：`scripts/download_data.py` 默认依次尝试 `huggingface.co` 与 `hf-mirror.com`；也可用 `--hf_endpoint https://hf-mirror.com` 或环境变量 `HF_ENDPOINT`。
- 下载模型：`run_local.py` 加 `--hf_mirror`，或设置 `HF_ENDPOINT=https://hf-mirror.com`（模型缓存在项目 `.cache/huggingface`，不落全局目录；缓存后本地加载优先离线缓存）。

**2. 没有 GPU 能跑吗？/ 如何启用本地 GPU？**
- 当前项目 `.venv` 初始为 CPU 版 torch；本地有 NVIDIA GPU 时先运行 `.venv/Scripts/python.exe scripts/local_env.py --install_cuda` 安装 CUDA 版 PyTorch（进入项目 `.venv`，不污染全局），再用 `scripts/local_env.py` 确认 `CUDA 可用: True`。
- `run_local.py --device auto` 会自动选择 GPU；也可 `--device cpu` 强制 CPU。CPU 上 Bi-LSTM 可训练但明显更慢（见耗时预估），Transformer 不建议在 CPU 上跑。

**3. 训练被中断（Ctrl+C / 关机 / 崩溃）怎么办？**
- 神经网络（Bi-LSTM、Bi-LSTM+Attention、Transformer）：重新运行同一 `run_local.py` / `run_experiments.py` 命令即可，脚本会自动给未完成 run 加 `--resume`，从最后一个已完成 epoch 的 `checkpoint.pt` 继续；完成标记 `_SUCCESS.json` 确保已完成 run 不重复训练；如训练已因早停结束，续训会直接补做测试评估而不再多训 epoch；
- 基线（Mean/TF-IDF）无 epoch checkpoint，若在完成前中断仅该基线 run 重跑；
- 阶段内单个 run 失败不会中断其余 run（`--fail_fast` 可恢复旧行为）；
- Transformer 默认同样保存完整 checkpoint，且**完全成功后自动删除 optimizer checkpoint 以节省磁盘空间**（`--keep_final_checkpoint` 可保留）；如确实空间/时间紧张可给 `run_experiments.py` 加 `--no_transformer_checkpoint`（不推荐，会失去 Transformer 断线续训能力）。

**4. Web 没有可用模型？**
- 本地先运行小样本/真实数据训练生成 `best_model.pt` 与 `model_card.json`（放入 `saved_models/` 或 `results/runs/`）；
- 或运行本地实验（`scripts/run_local.py --stage core`）后自动出现在 `results/runs/` 对应下拉列表；
- 实验看板页面不需要模型权重即可查看已有指标/图表。

**5. `git` 提交时 `data/sample.csv` 被忽略？**
`.gitignore` 中 `data/` 会忽略整个目录；首次提交请执行 `git add -f data/sample.csv`（已跟踪文件之后不受忽略规则影响）。真实数据与 `.cache/`、`.venv/` 不应提交。

**6. Python 版本/依赖问题？**
本地按 `AGENTS.md` 使用 Python 3.10.11 + 项目内 `.venv`。CUDA 版 PyTorch 通过 `.venv/Scripts/python.exe scripts/local_env.py --install_cuda` 安装到项目 `.venv`（下载缓存/临时文件在项目 `.cache/` 内）；若 CUDA 安装失败，检查 NVIDIA 驱动版本，或尝试 `--torch_spec "torch==2.11.0+cu128" --index_url https://download.pytorch.org/whl/cu128`。

**7. 指标如何解读？**
- 回归重点看 RMSE/MAE（越低越好）、Pearson/Spearman/R²（越高越好）；`level_*` 为按阈值映射到等级后的附加分类指标；
- 分类/有序重点看 Macro-F1、QWK、Accuracy、Ordinal MAE；RACE++ 类别不均衡，建议同时看 Macro-F1 与 Balanced Accuracy；
- `score_mae/score_rmse` 衡量预测映射到 0–1 难度分与归一化标签的误差（仅作辅助参考）。

---

## 局限性与改进方向

- 标签口径不同（真实作答错误率 / 学段分级 / 标注难度），跨数据集数值不可直接横向比较；难度本身受考生群体与考试环境影响，模型预测仅供参考，不能替代专家审题与实测校准。
- 受课程项目算力与时间限制，未进行大规模超参搜索；Bi-LSTM 未使用预训练词向量（可扩展 GloVe/FastText/中文预训练向量）；Transformer 默认采用轻量 DistilBERT/中文 BERT，可换更强模型。
- **数据质量/重复样本**：官方划分存在重复或跨划分重叠输入（详见 `results/eda_report.md`：DT-QDC 默认“题干+选项”输入在 test 中约 24% 与 train 完全相同；QDIFF 仅题干输入在 test 中约 58% 与 train 完全相同；RACE++ 完整输入基本唯一）。本项目**保持官方划分**以可比性优先，未使用测试集反向过滤训练集；因此 DT-QDC 与 QDIFF 的指标可能偏乐观，正式解读时应结合去重子集或独立测试。QDIFF 标签本身还存在同题不同答案者难度不一致的噪声。
- 注意力权重仅反映模型关注度，不等同于因果解释。
- 可扩展方向：多任务学习（难度 + Bloom 认知层级，需要完整 QC-Science 标注）、基于作答日志的 IRT/知识追踪联合建模、LLM few-shot 难度估计对比、跨域迁移（STAN）等。

---

## 参考资料与引用

- 参考代码：`karin0018/Question-Difficulty-Prediction`（<https://github.com/karin0018/Question-Difficulty-Prediction>，Apache-2.0，与 `RandolphVI/Question-Difficulty-Prediction` 同源）；仅参考其 TARNN/TACNN 与基线思路，代码为现代 PyTorch 重写。
- Huang et al., *Question Difficulty Prediction for READING Problems in Standard Tests*, AAAI 2017（TACNN）.
- Qiu et al., *Question Difficulty Prediction for Multiple Choice Problems in Medical Exams*, CIKM 2019（DAN）.
- Venktesh V et al., *Auxiliary Task Guided Interactive Attention Model for Question Difficulty Prediction*, AIED 2022（QDIFF）.
- Benedetto et al., *A Survey on Recent Approaches to Question Difficulty Estimation from Text*, ACM Computing Surveys 2023.
- Thuy et al., *Ordinality in Discrete-level Question Difficulty Estimation: Introducing Balanced DRPS and OrderedLogitNN*, arXiv:2507.00736, 2025.
- Devlin et al., *BERT*; Sanh et al., *DistilBERT*; Cui et al., *Revisiting Pre-trained Models for Chinese Natural Language Processing* (RoBERTa-wwm / RBT3).

---

## 版本管理（Git）

本项目已初始化为**本地 Git 仓库**（默认分支 `main`，未配置远程仓库，所有操作均在项目目录内完成）：

- **已跟踪**：源码、脚本、文档、测试、`requirements.txt`、`data/sample.csv`、`saved_models/` 演示权重、`results/local_demo/` 与 `results/eda_report.md`；
- **忽略（仅保留本地）**：`.venv/`、`.cache/`、`data/raw/`、`data/processed/`、`results/runs/`、`results/logs/`、`results/*.zip`、`saved_models/**/checkpoint.pt`、`__pycache__/`、`.pytest_cache/`、`*.log`、`*.tmp` 等（见 `.gitignore`）；
- **行尾与二进制**：`.gitattributes` 统一文本为 LF（Windows 脚本除外），图片/权重/压缩包标记为 binary；`.editorconfig` 统一 UTF-8 与缩进；
- **提交模板**：`.gitmessage`（本地配置 `commit.template=.gitmessage`），推荐格式 `<type>(<scope>): <标题>`；
- **本地 pre-commit hook**：`.githooks/pre-commit`（本地配置 `core.hooksPath=.githooks`），提交前用项目 `.venv` 对暂存的 `.py` 文件做语法检查，可用 `git commit --no-verify` 跳过；
- **本地配置**：`core.autocrlf=false`、`core.quotepath=false`、`commit.template=.gitmessage`、`core.hooksPath=.githooks`（仅写入项目内 `.git/config`，未修改全局 Git 配置）。

常用命令：

```bash
git status
git add -A
git commit -m "feat(train): 描述本次改动"
git log --oneline --decorate -10
git diff
git restore <file>          # 撤销工作区修改
git switch -c feature/xxx   # 新建分支
```

---

## 合规与环境说明

- 本地工作严格在项目目录 `D:/desktop/item` 内进行：使用项目内 `.venv`（Python 3.10.11）；pip 缓存、临时文件、HF/Matplotlib/Torch 缓存均指向项目内 `.cache/`；未修改全局配置或安装全局依赖。
- 数据下载与生成仅写入项目内 `data/raw/`、`data/processed/`、`.cache/`；真实数据集不随仓库分发。
- 全部训练在本机项目目录 `D:/desktop/item` 内完成：数据、权重、日志、结果、HF/Matplotlib/Torch 缓存均在项目目录或 `.cache/` 中；CUDA 版 PyTorch（如需）也安装于项目 `.venv`，不修改全局 Python 环境。
