# AI 赋能智慧教育 · 题目难度预测（Question Difficulty Prediction）

本项目是“AI + 教育”方向的课程与科研创新项目：基于 **PyTorch**，输入题目文本（及选项/上下文），自动预测题目难度（0–1 难度分或有序难度等级）。项目完成了从**数据下载与清洗、领域特征工程、多代神经网络模型复现与创新、Google Colab + Google Drive 断点续训全量实验、跨架构集成**到 **Streamlit Web 系统**的完整闭环。

核心思路是“**经典复现 + 多维教育领域创新 + Colab/Drive 云端训练 + Web 端交互展示**”：

- **经典基线复现**：复现参考仓库 `karin0018/Question-Difficulty-Prediction`（与 `RandolphVI/Question-Difficulty-Prediction` 同源，Apache-2.0）中的 **Bi-LSTM + Attention** 思想（TARNN/TACNN 系列），并使用现代 PyTorch 2.x 重新实现（Packed Bi-LSTM + Float32 安全掩码注意力），同时提供 Mean/Majority、TF-IDF+Ridge/LogisticRegression 与无注意力 Bi-LSTM 消融对照。
- **核心算法创新**：
  1. **26 维教育心理测量与语言学特征工程 + 门控融合（`models/features.py`）**：严格按 `input_mode` 提取无泄漏的题干认知线索（Bloom 高阶/基础词、否定/陷阱词、字符信息熵、词汇丰富度 TTR）、**干扰项迷惑度**（选项间 Jaccard 相似度、选项/题干重合度、选项长度方差）与**全文阅读复杂度**（突破序列 `max_len` 截断限制），通过残差门控模块 `GatedFeatureFusion` 与深度表示自适应融合；
  2. **多尺度卷积-双向记忆混合网络 `MS-AttnNet`（`models/ms_attn_net.py`）**：并行多尺度 Masked 1D-CNN（2/3/5-gram）+ 2 层 Packed Bi-LSTM 门控融合 + 4 头自适应注意力池化 + Multi-Sample Dropout；
  3. **严格秩一致有序回归 `OrderedLogitHead` + `Balanced DRPS`（`models/ordinal.py`）**：以严格递增可学习阈值（$\tau_0 < \tau_1 < \dots < \tau_{K-2}$）保证累积边界概率单调性，并联合边界类别加权 BCE 与连续分级概率评分（DRPS），消除传统 CORAL 阈值交叉与长尾类别失衡；
  4. **连续难度相关性优化与多任务协同损失 `DifficultyRegressionLoss`**：在回归主任务（如 DT-QDC 错误率预测）中联合 Huber 点损失、可微批次 Pearson 相关性损失、Pairwise 排序边界损失与辅助 `OrderedLogit` 离散分级头；
  5. **旗舰架构 `QDP-Transformer`（`models/qdp_transformer.py`）**：采用更强预训练底座（中文 `hfl/chinese-roberta-wwm-ext`、英文 `microsoft/deberta-v3-base`），集成**顶层 4 层加权池化**、**Float32 token 注意力池化（支持子词合并可视化）**、心理测量门控融合、**分层学习率衰减（LLRD）**与 Cosine Warmup 调度；
  6. **验证集寻优的跨架构 Stacking 集成 + 严格 Unseen 测试评估**：在 `scripts/build_results.py` 中自动以 `predictions_val.csv` 寻优多架构融合权重并在 `predictions_test.csv` 单次评估；同时单独汇报剔除跨划分重复题干后的 `summary_unseen.csv` 真实泛化指标；
- **Colab + Google Drive 断点续训全流程**：通过 `colab/QDP_Colab_Training.ipynb` 与 `scripts/run_colab.py`，支持 Drive 自动同步数据集与 HF 缓存、高速本地 SSD 训练 + epoch 级及 **epoch 内定时/抢占信号精确断点**原子同步至 Google Drive `MyDrive/QDP_AI_For_Edu`；
- **Streamlit Web 展示**：支持单题预测、批量预测、注意力词元热力图（同时支持 `Bi-LSTM+Attn`、`MS-AttnNet` 与 `QDP-Transformer`）、26 维心理测量指标卡片及实验看板。

> 数据集许可说明：DT-QDC、RACE、RACE-C、QDIFF 数据仅限研究/教育用途且不允许再分发。本仓库**不包含真实数据集原始数据**，仅包含下载/清洗脚本与合成的 `data/sample.csv`（30 条合成样例）。真实数据及缓存均放在 `data/raw/`、`data/processed/`、`.cache/`（均已 gitignore）。

---

## 目录结构

```
item/
├── AGENTS.md / request.md
├── README.md                       # 本文件
├── requirements.txt                # 本地完整依赖（Python 3.10.11 venv）
├── requirements-colab.txt          # Google Colab 轻量依赖（保留 Colab 原生 CUDA PyTorch）
├── .gitignore                      # 忽略 *.pyc、data/（除 sample.csv）、.venv/、.cache/、runs/ 等
├── .streamlit/config.toml          # Streamlit 本地配置
├── app.py                          # Streamlit Web 系统入口
├── train.py                        # 统一训练/评估脚本（支持精确 epoch 内断点续训与 Drive 备份）
├── utils.py                        # 缓存重定向、tokenizer、指标、Cosine/Linear 调度、原子读写
├── inference.py                    # 模型发现与推理（含子词注意力合并与心理测量特征输出）
├── colab/
│   └── QDP_Colab_Training.ipynb    # Google Colab 一键分阶段训练与断点续训 Notebook
├── models/
│   ├── __init__.py                 # 模型与损失注册表
│   ├── features.py                 # 26 维教育心理测量/语言学特征与 GatedFeatureFusion
│   ├── bilstm_attn.py              # Bi-LSTM（+ masked additive attention）
│   ├── ms_attn_net.py              # MS-AttnNet（多尺度 CNN + Packed BiLSTM + 4头注意力 + 心理测量融合）
│   ├── ordinal.py                  # CORAL、OrderedLogitHead、BalancedOrdinalLoss、DifficultyRegressionLoss
│   ├── transformer_model.py        # 基础 BERT/DistilBERT 封装与 tokenize
│   └── qdp_transformer.py          # 旗舰 QDP-Transformer（多层池化 + 注意力 + 心理测量融合 + LLRD）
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
│   ├── make_colab_bundle.py        # 打包干净源码为 upload_bundle/qdp_code_bundle.zip
│   ├── run_colab.py                # Google Colab + Drive 自动化训练/同步/汇总/打包入口
│   ├── run_experiments.py          # 6 阶段 68 runs 实验矩阵（支持跳过/epoch 内外续训/Drive 备份）
│   ├── run_local.py                # 本地训练一键入口（GPU/CPU）
│   ├── local_env.py                # 本地环境检查 + 项目内安装 CUDA 版 PyTorch
│   ├── train_status.py             # 读取 runs/ 查看 6 个阶段 completed/in_progress/pending 进度
│   ├── build_results.py            # 汇总表、Unseen 泛化表、Seed/跨架构集成、Loss 图并更新 README
│   └── pack_outputs.py             # 实验输出轻量打包（含 predictions_val / cross_ensemble）
├── docs/
│   ├── COLAB_TRAIN_GUIDE.md        # Google Colab + Google Drive 训练与断点续训详细操作手册
│   ├── LOCAL_TRAIN_GUIDE.md        # 本地 GPU/CPU 训练操作手册
│   └── plan.md                     # 项目计划与实验设计
├── saved_models/                   # 本地演示权重
├── results/                        # 实验结果、汇总表、图表
└── tests/
    └── test_pipeline.py            # pytest 单元测试与断点续训/创新模块验证
```

---

## 数据集

| 数据集 | 语言 / 领域 | 规模（train / val / test） | 标签 | 链接 |
|---|---|---|---|---|
| **DT-QDC** | 中文，驾考理论题 | 11,944 / 1,493 / 1,496（共 14,933） | `wrongRate` ∈ [0,1] 连续难度；`difficulty` 1–5 等级 | GitHub: <https://github.com/wusj18/DT-QDC>；论文: <https://aclanthology.org/2020.coling-main.569/> |
| **RACE++**（RACE + RACE-C） | 英文，阅读理解选择题 | 100,568 / 5,599 / 5,642（共 111,809） | 3 个有序等级：middle school=0 / high school=1 / college=2 | RACE: <https://huggingface.co/datasets/ehovy/race>；RACE-C: <https://huggingface.co/datasets/tasksource/race-c> |
| **QDIFF Science QA（QA-data）** | 英文，科学问答 | 2,768 / 308 / 342（共 3,142） | `DifficultyFromAnswerer`：easy / medium / hard | GitHub: <https://github.com/VenkteshV/QDIFF_AIED_2022>；论文: <https://arxiv.org/abs/2207.01494> |
| **Sample（合成）** | 中英混合 | 18 / 6 / 6（共 30） | 合成 0–1 分数 + 3 级 | 本仓库 `data/sample.csv` |

**下载完整数据**（如在本地使用，Colab 会自动下载并缓存到 Drive）：

```bash
.venv/Scripts/python.exe scripts/download_data.py --datasets dtqdc racepp qdiff
# 访问 Hugging Face 较慢时可指定镜像：
.venv/Scripts/python.exe scripts/download_data.py --datasets racepp --hf_endpoint https://hf-mirror.com
```

---

## 模型与创新方法汇总

### 1. 模型家族清单

| 模型标识 | 定位 | 核心结构与创新点 |
|---|---|---|
| `mean` / `tfidf_ridge` / `tfidf_logreg` | 传统基线 | 均值/多数类下界；中英混合 1–2gram TF-IDF（统一截断到 `max_len`）+ Ridge / LogisticRegression |
| `bilstm` / `bilstm_attn` | 经典复现 | Embedding(128) + 2层 Packed Bi-LSTM(128) + Float32 安全掩码加法注意力 + Mean/Max 池化 |
| `ms_attn_net` | **创新轻量网络** | Spatial Dropout + **并行多尺度 Masked 1D-CNN(2/3/5)** + 2层 Packed Bi-LSTM 门控融合 + **4头注意力池化** + **26 维心理测量特征门控融合** + Multi-Sample Dropout + `OrderedLogit`/Multi-Task |
| `transformer` | 预训练对照 | `bert-base-chinese`（DT-QDC）/ `distilbert-base-uncased`（RACE++/QDIFF）+ Mean Pooling |
| `qdp_transformer` | **旗舰创新网络** | `hfl/chinese-roberta-wwm-ext`（中文）/ `microsoft/deberta-v3-base`（英文）+ **顶层4层加权池化** + Token 注意力池化 + **心理测量门控融合** + **OrderedLogit+Balanced DRPS / 多任务 Pearson+Pairwise 排序损失** + **LLRD** + Cosine Warmup |

### 2. 实验矩阵（`scripts/run_experiments.py`，共 6 阶段 68 runs）

| 阶段 | 内容 | 数量 |
|---|---|---:|
| `core` | Mean / TF-IDF 基线 + Bi-LSTM + Bi-LSTM+Attention（3 seeds） | 18 |
| `improved` | CORAL 有序分类基线与 Bi-LSTM+Attention（3 seeds） | 10 |
| `innovative_rnn` | **MS-AttnNet** + OrderedLogit/Balanced DRPS + 多任务排序损失 + 心理测量融合（3 seeds） | 12 |
| `transformer` | 经典 BERT / DistilBERT 微调对照 | 9 |
| `innovative_transformer` | **QDP-Transformer**（Chinese-RoBERTa-wwm-ext / DeBERTa-v3-base + LLRD） | 12 |
| `ablation` | 输入模式消融（4）+ 心理测量特征/多任务排序损失消融（3） | 7 |

---

## 推荐方案：Google Colab + Google Drive 云端 GPU 训练

详细图文步骤与断线续训原理见 **[`docs/COLAB_TRAIN_GUIDE.md`](docs/COLAB_TRAIN_GUIDE.md)**：

1. 项目代码与入口 Notebook 已上传至你的 Google Drive 目录 **`MyDrive/QDP_AI_For_Edu/`**。
2. 在 Drive 中进入 `QDP_AI_For_Edu/colab/`，使用 **Google Colaboratory** 打开 `QDP_Colab_Training.ipynb`，将运行时切换为 **GPU（T4 / L4 / A100）**。
3. 按顺序运行 Notebook 单元格（初始化环境 → 缓存数据 → 冒烟测试 → 分阶段执行 `core` / `improved` / `innovative_rnn` / `ablation` / `transformer` / `innovative_transformer` → 一键汇总并打包 `qdp_colab_outputs.zip` 到 Drive `outputs/results/`）。
4. **断点续训保障**：
   - 训练在 Colab 本地高速 SSD 运行，每个 epoch 与每 10 分钟（以及 Colab 抢占 `SIGTERM` 信号时）自动原子镜像 `checkpoint.pt`、`best_model.pt`、`history.csv` 至 Drive `outputs/runs/`；
   - 支持 **epoch 内确定性样本顺序续训**：即使在一个超长 epoch 中途断线，重连重跑同一单元格即可接续剩余样本；
   - 完成后写入 `_SUCCESS.json`，后续重跑自动跳过已完成 run，并自动清理大体积 Transformer 优化器 `checkpoint.pt` 以节省 Drive 空间。
5. 训练完成后下载 `qdp_colab_outputs.zip` 解压回本地项目根目录，运行：
   ```bash
   .venv/Scripts/python.exe scripts/build_results.py --update_readme
   .venv/Scripts/python.exe -m streamlit run app.py
   ```

---

## 本地快速验证与 Web 系统启动

### 1. 本地虚拟环境准备（Python 3.10.11，严格项目内 `.venv`）

```bash
cd D:/desktop/item
py -3.10 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip setuptools wheel
.venv/Scripts/python.exe -m pip install -r requirements.txt
# 如需本地 NVIDIA GPU 训练：
.venv/Scripts/python.exe scripts/local_env.py --install_cuda
```

### 2. 冒烟训练与单元测试

```bash
.venv/Scripts/python.exe train.py --dataset sample --model ms_attn_net --task ordinal --epochs 3 --out_dir saved_models/demo
.venv/Scripts/python.exe -m pytest -q tests/test_pipeline.py
```

### 3. 启动 Streamlit Web 系统

```bash
.venv/Scripts/python.exe -m streamlit run app.py
```

功能包含：**单题预测**（含词元注意力热力图 + 26 维心理测量复杂度面板）、**批量预测**（CSV 上传与导出）、**实验看板**（含多种子对比、跨架构 Stacking 集成与 Unseen 泛化表）、**模型与数据说明**。

---

## 实验结果

> 正式结果表与 Loss 曲线由 `scripts/build_results.py --update_readme` 根据 `results/runs/*/metrics.json` 自动生成并填充到下方标记区域（多 seed 报告 mean ± std，完整数值见 `results/summary_mean_std.csv`、`results/summary_unseen.csv`、`results/ensemble_metrics.csv`、`results/cross_ensemble_metrics.csv`）。

<!-- RESULTS_TABLE_START -->
> 待 Colab / 本地正式实验完成后将 `qdp_colab_outputs.zip` 解压回本项目，运行：
> `.venv/Scripts/python.exe scripts/build_results.py --update_readme`
> 自动生成三个数据集 × 多代模型对比表、Seed 集成表与跨架构 Stacking 集成表。
<!-- RESULTS_TABLE_END -->

### Loss 曲线

<!-- LOSS_FIGURES_START -->
> 待正式实验完成后自动插入各数据集主模型的 Loss 曲线（`results/figures/*.png`）。
<!-- LOSS_FIGURES_END -->

### 本地验证结果（CPU 演示模型，单 seed，非最终多 seed 结果）

本地使用项目内 `.venv`（Python 3.10.11，CPU）训练了以下演示模型，权重已放在 `saved_models/`，可直接用于 Web 应用演示；正式多 seed / 全量创新模型结果请以 Colab GPU 实验输出为准。

| 数据集 | 任务 | 模型 | 输入 | Seed | 测试集指标 | 说明 |
|---|---|---|---|---|---|---|
| DT-QDC | 回归 0–1 | Bi-LSTM + Attention | qo | 42 | RMSE=0.1277, MAE=0.0976, Pearson=0.5470, Spearman=0.5750, R²=0.2969；Level-MacroF1=0.2486, Level-QWK=0.4198 | 12 epoch 上限，早停于 epoch 7（best epoch 2，val RMSE=0.1264），CPU 约 7.3 分钟 |
| QDIFF | 分类 | Bi-LSTM + Attention | q | 42 | Acc=0.6696, Macro-F1=0.6473, QWK=0.5411, Ord-MAE=0.4035 | 12 epochs（best epoch 7，val Macro-F1=0.6641），约 72 秒 |
| QDIFF | 有序分类（CORAL） | Bi-LSTM + Attention | q | 42 | Acc=0.6287, Macro-F1=0.6047, QWK=0.5042, Ord-MAE=0.4474 | 早停于 epoch 11（best epoch 6，val Macro-F1=0.6838），约 67 秒 |

**本地演示模型 Loss 曲线**（完整汇总见 `results/local_demo/summary_table.md`）：

![DT-QDC local BiLSTM+Attn loss](results/local_demo/figures/bilstm_attn_regression_qo_seed42.png)

![QDIFF local BiLSTM+Attn classification loss](results/local_demo/figures/bilstm_attn_classification_q_seed42.png)

![QDIFF local BiLSTM+Attn ordinal loss](results/local_demo/figures/bilstm_attn_ordinal_q_seed42.png)

---

## 参考资料与引用

- 参考代码：`karin0018/Question-Difficulty-Prediction`（<https://github.com/karin0018/Question-Difficulty-Prediction>，Apache-2.0，与 `RandolphVI/Question-Difficulty-Prediction` 同源）。
- Huang et al., *Question Difficulty Prediction for READING Problems in Standard Tests*, AAAI 2017（TACNN）.
- Qiu et al., *Question Difficulty Prediction for Multiple Choice Problems in Medical Exams*, CIKM 2019（DAN）.
- Venktesh V et al., *Auxiliary Task Guided Interactive Attention Model for Question Difficulty Prediction*, AIED 2022（QDIFF）.
- Benedetto et al., *A Survey on Recent Approaches to Question Difficulty Estimation from Text*, ACM Computing Surveys 2023.
- Thuy et al., *Ordinality in Discrete-level Question Difficulty Estimation: Introducing Balanced DRPS and OrderedLogitNN*, arXiv:2507.00736, 2025.
- Cao et al., *Rank Consistent Ordinal Regression for Neural Networks with Application to Age Estimation*（CORAL）, Pattern Recognition Letters 2020.
- Devlin et al., *BERT*; Sanh et al., *DistilBERT*; Cui et al., *Chinese-RoBERTa-wwm-ext*; He et al., *DeBERTaV3*.

---

## 合规与环境说明

- 本地工作严格在项目目录 `D:/desktop/item` 内进行：使用项目内 `.venv`（Python 3.10.11）；pip 缓存、临时文件、HF/Matplotlib/Torch 缓存均指向项目内 `.cache/`；未修改全局配置或安装全局依赖。
- 真实数据集与大型训练断点不纳入 Git 跟踪；Colab 云端训练产物全部保存于你个人的 Google Drive 目录 `MyDrive/QDP_AI_For_Edu/`。
