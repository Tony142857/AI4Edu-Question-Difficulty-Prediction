# AI 赋能智慧教育 · 题目难度预测（Question Difficulty Prediction / EduDiff）

本项目是“AI + 教育”方向的课程与科研创新项目：基于 **PyTorch**，输入题目文本（及选项/上下文），自动预测题目难度（0–1 难度分或有序难度等级）。项目完成了从**数据下载与清洗、领域特征工程、多代神经网络模型复现与创新、Google Colab + Google Drive 断点续训全量实验、跨架构集成**到 **Streamlit Web 系统**的完整闭环。

核心思路是“**经典复现 + 多维教育领域创新 + Colab/Drive 云端训练 + EduDiff Web 交互展示**”：

- **经典基线复现**：复现参考仓库 `karin0018/Question-Difficulty-Prediction`（与 `RandolphVI/Question-Difficulty-Prediction` 同源，Apache-2.0）中的 **Bi-LSTM + Attention** 思想（TARNN/TACNN 系列），并使用现代 PyTorch 2.x 重新实现（Packed Bi-LSTM + Float32 安全掩码注意力），同时提供 Mean/Majority、TF-IDF+Ridge/LogisticRegression 与无注意力 Bi-LSTM 消融对照。
- **核心算法创新**：
  1. **26 维教育心理测量与语言学特征工程 + 门控融合（`models/features.py`）**：严格按 `input_mode` 提取无泄漏的题干认知线索（Bloom 高阶/基础词、否定/陷阱词、字符信息熵、词汇丰富度 TTR）、**干扰项迷惑度**（选项间 Jaccard 相似度、选项/题干重合度、选项长度方差）与**全文阅读复杂度**（突破序列 `max_len` 截断限制），通过残差门控模块 `GatedFeatureFusion` 与深度表示自适应融合；
  2. **多尺度卷积-双向记忆混合网络 `MS-AttnNet`（`models/ms_attn_net.py`）**：并行多尺度 Masked 1D-CNN（2/3/5-gram）+ 2 层 Packed Bi-LSTM 门控融合 + 4 头自适应注意力池化 + Multi-Sample Dropout；
  3. **严格秩一致有序回归 `OrderedLogitHead` + `Balanced DRPS`（`models/ordinal.py`）**：以严格递增可学习阈值（$\tau_0 < \tau_1 < \dots < \tau_{K-2}$）保证累积边界概率单调性，并联合边界类别加权 BCE 与连续分级概率评分（DRPS），消除传统 CORAL 阈值交叉与长尾类别失衡；
  4. **连续难度相关性优化与多任务协同损失 `DifficultyRegressionLoss`**：在回归主任务（如 DT-QDC 错误率预测）中联合 Huber 点损失、可微批次 Pearson 相关性损失、Pairwise 排序边界损失与辅助 `OrderedLogit` 离散分级头；
  5. **旗舰架构 `QDP-Transformer`（`models/qdp_transformer.py`）**：采用更强预训练底座（中文 `hfl/chinese-roberta-wwm-ext`、英文 `roberta-base`（支持原生 BF16 + SDPA 加速，亦可经 `--encoder_name` 切换 `microsoft/deberta-v3-base`）），集成**顶层 4 层加权池化**、**Float32 token 注意力池化（支持子词合并可视化）**、心理测量门控融合、**分层学习率衰减（LLRD）**与 Cosine Warmup 调度；
  6. **验证集寻优的跨架构 Stacking 集成 + 严格 Unseen 测试评估**：在 `scripts/build_results.py` 中自动以 `predictions_val.csv` 寻优多架构融合权重并在 `predictions_test.csv` 单次评估；同时单独汇报剔除跨划分重复题干后的 `summary_unseen.csv` 真实泛化指标；
- **Colab + Google Drive 断点续训全流程**：通过 `colab/QDP_Colab_Training.ipynb` 与 `scripts/run_colab.py`，支持 Drive 自动同步数据集与 HF 缓存、高速本地 SSD 训练 + epoch 级及 **epoch 内定时/抢占信号精确断点**原子同步至 Google Drive `MyDrive/QDP_AI_For_Edu`；
- **EduDiff Streamlit Web 展示（组员新增前端）**：采用统一墨绿主题与离线 HTML/SVG 插画，提供**单题预测**（注意力词元热力图 + 26 维心理测量指标卡片 + 会话内最近预测）、**批量预测**（CSV 模板与导出）、**试卷分析**（整卷难度分布、困难题目标占比、优先复核题目与可打印 HTML 报告）、**实验看板**（多种子、Stacking、Unseen 与误差分析图）及**模型与数据**说明五个页面；支持 `Bi-LSTM+Attn`、`MS-AttnNet`、`QDP-Transformer` 与基础 Transformer 的在线推理。

> 数据集许可说明：DT-QDC、RACE、RACE-C、QDIFF 数据仅限研究/教育用途且不允许再分发。本仓库**不包含真实数据集原始数据**，仅包含下载/清洗脚本与合成的 `data/sample.csv`（30 条合成样例）。真实数据及缓存均放在 `data/raw/`、`data/processed/`、`.cache/`（均已 gitignore）。

## 项目组

第 01 组 · 选题 3（题目难度预测）。以下分工表来自组员整合版本，姓名、学号与实际贡献由组员核对后填写：

| 姓名 | 学号 | 计划分工 | 核对材料 |
| --- | --- | --- | --- |
|  |  | 数据处理与质量检查 | 三套数据的标签、划分和题干重叠统计 |
|  |  | 模型复现与训练 | Bi-LSTM 对照、训练日志与损失曲线 |
|  |  | 实验评估与误差分析 | 多种子指标、难题召回率和误判案例 |
|  |  | Web 系统与项目维护 | 单题和批量测试、整卷导出、仓库与演示 |

---

## 目录结构

```
item/
├── AGENTS.md / request.md
├── README.md                       # 本文件
├── requirements.txt                # 直接依赖（Python 3.10–3.12；CUDA 版 torch 由 local_env.py 安装）
├── requirements-colab.txt          # Google Colab 轻量依赖（保留 Colab 原生 CUDA PyTorch）
├── .gitignore                      # 忽略 *.pyc、data/（除 sample.csv）、.venv/、.cache/、runs/ 等
├── .streamlit/config.toml          # Streamlit 本地配置（EduDiff 墨绿主题）
├── app.py                          # EduDiff Streamlit Web 入口（5 个页面）
├── interface.py / interface.css    # 前端展示组件：主题、SVG 插画、仪表盘与概率条
├── paper.py                        # 试卷分析：整卷难度分布、复核建议与 HTML 报告导出
├── start.bat                       # Windows 一键创建/检查 .venv 并启动 Web 系统
├── train.py                        # 统一训练/评估脚本（支持 --file_path 自定义 CSV、epoch 内断点续训与 Drive 备份）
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
│   ├── pack_outputs.py             # 实验输出轻量打包（含 predictions_val / cross_ensemble）
│   ├── analyze.py                  # 从归档结果重建总览/损失/误差/架构图（results/analysis）
│   ├── report_figures.py           # 重建分布、规模对照、置信度等报告图与 CSV
│   ├── verify_report.py            # 离线复算报告中的重叠、集成、置信度与案例
│   └── paired_study.py             # QDIFF 3 seeds Bi-LSTM vs Bi-LSTM+Attn 配对复现
├── docs/
│   ├── COLAB_TRAIN_GUIDE.md        # Google Colab + Google Drive 训练与断点续训详细操作手册
│   ├── LOCAL_TRAIN_GUIDE.md        # 本地 GPU/CPU 训练与结果复核操作手册
│   ├── plan.md                     # 项目计划与实验设计
│   ├── demo_batch.csv / paper_dtqdc.csv / paper_qdiff.csv  # 前端批量预测/试卷分析示例
│   └── screens/*.png               # 单题/批量/试卷分析/看板/模型数据页面截图
├── saved_models/                   # 本地演示权重（含 QDIFF MS-AttnNet 有序演示模型）
├── results/                        # 实验结果、汇总表、图表、analysis/ 与 paired/ 分析产物
└── tests/
    ├── test_pipeline.py            # pytest 单元测试与断点续训/创新模块验证
    ├── test_delivery.py            # 自定义 CSV 加载与打包模型推理验收测试
    └── test_paper.py               # 试卷分析分组与 HTML 转义测试
```

---

## 数据集

| 数据集 | 语言 / 领域 | 规模（train / val / test） | 标签 | 链接 |
|---|---|---|---|---|
| **DT-QDC** | 中文，驾考理论题 | 11,944 / 1,493 / 1,496（共 14,933） | `wrongRate` ∈ [0,1] 连续难度；`difficulty` 1–5 等级 | GitHub: <https://github.com/wusj18/DT-QDC>；论文: <https://aclanthology.org/2020.coling-main.569/> |
| **RACE++**（RACE + RACE-C） | 英文，阅读理解选择题 | 100,568 / 5,599 / 5,642（共 111,809） | 3 个有序等级：middle school=0 / high school=1 / college=2 | RACE: <https://huggingface.co/datasets/ehovy/race>；RACE-C: <https://huggingface.co/datasets/tasksource/race-c> |
| **QDIFF Science QA（QA-data）** | 英文，科学问答 | 2,768 / 308 / 342（共 3,418） | `DifficultyFromAnswerer`：easy / medium / hard | GitHub: <https://github.com/VenkteshV/QDIFF_AIED_2022>；论文: <https://arxiv.org/abs/2207.01494> |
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
| `qdp_transformer` | **旗舰创新网络** | `hfl/chinese-roberta-wwm-ext`（中文）/ `roberta-base`（英文，支持原生 BF16 + SDPA 加速，亦可经 `--encoder_name` 切换 `microsoft/deberta-v3-base`）+ **顶层4层加权池化** + Token 注意力池化 + **心理测量门控融合** + **OrderedLogit+Balanced DRPS / 多任务 Pearson+Pairwise 排序损失** + **LLRD** + Cosine Warmup |

### 2. 实验矩阵（`scripts/run_experiments.py`，共 6 阶段 68 runs）

| 阶段 | 内容 | 数量 |
|---|---|---:|
| `core` | Mean / TF-IDF 基线 + Bi-LSTM + Bi-LSTM+Attention（3 seeds） | 18 |
| `improved` | CORAL 有序分类基线与 Bi-LSTM+Attention（3 seeds） | 10 |
| `innovative_rnn` | **MS-AttnNet** + OrderedLogit/Balanced DRPS + 多任务排序损失 + 心理测量融合（3 seeds） | 12 |
| `transformer` | 经典 BERT / DistilBERT 微调对照 | 9 |
| `innovative_transformer` | **QDP-Transformer**（Chinese-RoBERTa-wwm-ext / RoBERTa-base + LLRD，英文可切换 DeBERTa-v3-base） | 12 |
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
# 合成样例冒烟（可指定自定义 CSV：--file_path data/sample.csv）
.venv/Scripts/python.exe train.py --dataset sample --file_path data/sample.csv --model ms_attn_net --task ordinal --epochs 3 --out_dir saved_models/demo
.venv/Scripts/python.exe -m pytest -q
# 可选：重建报告分析图 / 离线复算报告数据（均不训练、不下载题库）
.venv/Scripts/python.exe scripts/analyze.py
.venv/Scripts/python.exe scripts/report_figures.py
.venv/Scripts/python.exe scripts/verify_report.py
```

`--file_path` 可读取与 `data/sample.csv` 同表头的自定义 CSV：`id` 唯一、`split` 覆盖 train/val/test、`label` ∈ [0,1]、`class_label` 从 0 开始；`--dataset` 需选择与标签语义匹配的配置，不同数据使用独立 `--out_dir`。

### 3. 启动 EduDiff Web 系统

```bash
# Windows 也可直接双击 start.bat（首次会创建/检查 .venv 并安装 requirements.txt）
.venv/Scripts/python.exe -m streamlit run app.py
```

浏览器打开 `http://localhost:8501`（按 Ctrl+C 停止；只加载来源可信的权重）。界面和功能来自组员新增的前端模块（`interface.py` / `interface.css` / `paper.py`），所有 CSS/SVG 资源均离线内联，不依赖外网：

- **单题预测**：默认加载可用的演示权重；支持“换个示例”、手动提交后保留当前模型最近 5 次题干摘要与分数（仅会话内，可清空）；显示难度仪表盘、等级概率/有序边界概率，以及可悬停查看权重的词元注意力热力图和 26 维心理测量特征卡片；回归显示预计错误率（%），分类/有序显示归一化难度值（不表示答错概率）；
- **批量预测**：下载当前领域的 CSV 模板（DT-QDC 使用 `docs/demo_batch.csv`），上传后逐题预测并下载结果；最多处理前 5,000 行，空白题干会报错；显示平均/最小/最大难度与等级分布；
- **试卷分析（新增）**：支持 DT-QDC 与 QDIFF 的示例整卷（各 10 题，`docs/paper_*.csv`）或上传 1–5,000 题 CSV；中文驾考按 1–2 / 3 / 4–5 级分为简单/中等/困难，科学题沿用三级；可调整困难题目标占比（默认 20% 仅作示例），输出组卷建议、优先复核题目、全卷明细，并可下载包含题干的 HTML 报告（可在浏览器打印为 PDF）；
- **实验看板**：展示 68-run 汇总、Seed/跨架构 Stacking 集成、Unseen 泛化表、数据集概览、Loss 曲线及 `results/analysis/` 中的模型对照与误差分析图；
- **模型与数据**：展示模型结构图 `results/analysis/architecture.png`、各模型说明、数据集来源/许可/规模（中文驾考 14,933；英语阅读 111,809；科学问答 3,418）与局限性说明。

> RACE++ 与大型预训练模型仅附实验记录、未随仓库打包权重；如需在线推理，把包含 `best_model.pt` 与 `model_card.json` 的完整目录放到 `saved_models/`（并准备对应分词器）。完整数据下载与全量训练见 [`docs/COLAB_TRAIN_GUIDE.md`](docs/COLAB_TRAIN_GUIDE.md) 与 [`docs/LOCAL_TRAIN_GUIDE.md`](docs/LOCAL_TRAIN_GUIDE.md)。

**页面截图**（`docs/screens/`）：

![单题预测](docs/screens/single.png)

![批量预测](docs/screens/batch.png)

![试卷分析](docs/screens/paper.png)

![实验看板](docs/screens/dashboard.png)

![模型与数据](docs/screens/info.png)

---

## 实验结果

> 正式结果表与 Loss 曲线由 `scripts/build_results.py --update_readme` 根据 `results/runs/*/metrics.json` 自动生成并填充到下方标记区域（多 seed 报告 mean ± std，完整数值见 `results/summary_mean_std.csv`、`results/summary_unseen.csv`、`results/ensemble_metrics.csv`、`results/cross_ensemble_metrics.csv`）。

<!-- RESULTS_TABLE_START -->
> 下表由 `scripts/build_results.py` 根据 `results/runs/*/metrics.json` 自动生成；多 seed 报告 mean ± std，完整数值见 `results/summary_mean_std.csv` 与 `results/summary_table.md`。

### dtqdc · regression
| 模型 | 输入 | Seeds | RMSE↓ | MAE↓ | Pearson↑ | Spearman↑ | R²↑ | Level-MacroF1↑ |
|---|---|---|---|---|---|---|---|---|
| mean | qo | 1 | 0.1524 | 0.1251 | 0.0000 | 0.0000 | -0.0011 | 0.0862 |
| tfidf_ridge | qo | 1 | 0.1187 | 0.0887 | 0.6307 | 0.6703 | 0.3928 | 0.3276 |
| bilstm | qo | 1 | 0.1294 | 0.0958 | 0.5380 | 0.5682 | 0.2788 | 0.2632 |
| bilstm_attn | q | 1 | 0.1353 | 0.1016 | 0.4889 | 0.5254 | 0.2114 | 0.2870 |
| bilstm_attn | qo | 3 | 0.1295 ± 0.0008 | 0.0987 ± 0.0019 | 0.5332 ± 0.0080 | 0.5714 ± 0.0085 | 0.2776 ± 0.0088 | 0.2602 ± 0.0095 |
| ms_attn_net_nopsych | qo | 1 | 0.1235 | 0.0864 | 0.6068 | 0.6459 | 0.3427 | 0.3823 |
| ms_attn_net_nomtl | qo | 1 | 0.1235 | 0.0864 | 0.6023 | 0.6534 | 0.3424 | 0.3636 |
| ms_attn_net | qo | 3 | 0.1227 ± 0.0030 | 0.0853 ± 0.0016 | 0.6144 ± 0.0160 | 0.6592 ± 0.0094 | 0.3513 ± 0.0314 | 0.3882 ± 0.0178 |
| transformer | qo | 2 | 0.1173 ± 0.0028 | 0.0795 ± 0.0001 | 0.6646 ± 0.0070 | 0.7060 ± 0.0034 | 0.4065 ± 0.0286 | 0.4081 ± 0.0105 |
| qdp_transformer | qo | 3 | 0.1228 ± 0.0010 | 0.0837 ± 0.0005 | 0.6292 ± 0.0033 | 0.6877 ± 0.0058 | 0.3504 ± 0.0110 | 0.3902 ± 0.0084 |

### dtqdc · ordinal
| 模型 | 输入 | Seeds | Acc↑ | MacroF1↑ | QWK↑ | Ord-MAE↓ | Score-MAE↓ |
|---|---|---|---|---|---|---|---|
| tfidf_logreg | qo | 1 | 0.4184 | 0.4168 | 0.5736 | 0.8656 | 0.0975 |
| bilstm_attn | qo | 3 | 0.3997 ± 0.0057 | 0.3827 ± 0.0030 | 0.5700 ± 0.0138 | 0.8122 ± 0.0104 | 0.0915 ± 0.0011 |
| ms_attn_net | qo | 3 | 0.3632 ± 0.0183 | 0.3513 ± 0.0166 | 0.5649 ± 0.0262 | 0.9494 ± 0.0429 | 0.0960 ± 0.0015 |
| transformer | qo | 1 | 0.4519 | 0.4337 | 0.6575 | 0.7045 | 0.0770 |
| qdp_transformer | qo | 2 | 0.3680 ± 0.0364 | 0.3669 ± 0.0361 | 0.5904 ± 0.0521 | 0.8967 ± 0.0903 | 0.0998 ± 0.0069 |

### racepp · classification
| 模型 | 输入 | Seeds | Acc↑ | MacroF1↑ | QWK↑ | Ord-MAE↓ | Score-MAE↓ |
|---|---|---|---|---|---|---|---|
| mean | qoc | 1 | 0.2545 | 0.1353 | 0.0000 | 0.8710 | 0.4355 |
| tfidf_logreg | qoc | 1 | 0.7561 | 0.7162 | 0.6785 | 0.2490 | 0.1494 |
| bilstm | qoc | 1 | 0.7207 | 0.6908 | 0.6520 | 0.2855 | 0.1613 |
| bilstm_attn | qoc | 3 | 0.7480 ± 0.0067 | 0.6967 ± 0.0145 | 0.6486 ± 0.0201 | 0.2585 ± 0.0093 | 0.1482 ± 0.0091 |
| transformer | qoc | 1 | 0.8180 | 0.8105 | 0.7622 | 0.1836 | 0.1076 |
| qdp_transformer | qoc | 1 | 0.8906 | 0.8876 | 0.8478 | 0.1106 | 0.0637 |

### racepp · ordinal
| 模型 | 输入 | Seeds | Acc↑ | MacroF1↑ | QWK↑ | Ord-MAE↓ | Score-MAE↓ |
|---|---|---|---|---|---|---|---|
| bilstm_attn | q | 1 | 0.6696 | 0.6173 | 0.5247 | 0.3405 | 0.1979 |
| bilstm_attn | qo | 1 | 0.7067 | 0.6683 | 0.6202 | 0.2987 | 0.1823 |
| bilstm_attn | qoc | 3 | 0.7470 ± 0.0052 | 0.6973 ± 0.0064 | 0.6523 ± 0.0132 | 0.2577 ± 0.0065 | 0.1501 ± 0.0128 |
| ms_attn_net_nopsych | qoc | 1 | 0.7118 | 0.6601 | 0.6065 | 0.2971 | 0.1686 |
| ms_attn_net | qoc | 3 | 0.7358 ± 0.0053 | 0.6830 ± 0.0040 | 0.6375 ± 0.0035 | 0.2713 ± 0.0061 | 0.1559 ± 0.0036 |
| transformer | qoc | 2 | 0.8149 ± 0.0257 | 0.7986 ± 0.0133 | 0.7524 ± 0.0198 | 0.1873 ± 0.0254 | 0.1064 ± 0.0177 |
| qdp_transformer | qoc | 3 | 0.8293 ± 0.0031 | 0.8285 ± 0.0048 | 0.7878 ± 0.0046 | 0.1727 ± 0.0034 | 0.0800 ± 0.0011 |

### qdiff · classification
| 模型 | 输入 | Seeds | Acc↑ | MacroF1↑ | QWK↑ | Ord-MAE↓ | Score-MAE↓ |
|---|---|---|---|---|---|---|---|
| mean | q | 1 | 0.3918 | 0.1877 | 0.0000 | 0.8567 | 0.4284 |
| tfidf_logreg | q | 1 | 0.6637 | 0.6457 | 0.5421 | 0.4123 | 0.2689 |
| bilstm | q | 1 | 0.6754 | 0.6570 | 0.5472 | 0.3977 | 0.2186 |
| bilstm_attn | q | 3 | 0.6569 ± 0.0017 | 0.6336 ± 0.0044 | 0.5239 ± 0.0160 | 0.4191 ± 0.0017 | 0.2296 ± 0.0058 |
| bilstm_attn | qc | 1 | 0.6316 | 0.6109 | 0.5001 | 0.4591 | 0.2396 |
| transformer | q | 2 | 0.6827 ± 0.0103 | 0.6611 ± 0.0123 | 0.6077 ± 0.0035 | 0.3728 ± 0.0062 | 0.2062 ± 0.0089 |
| qdp_transformer | q | 1 | 0.6842 | 0.6700 | 0.5950 | 0.3801 | 0.2104 |

### qdiff · ordinal
| 模型 | 输入 | Seeds | Acc↑ | MacroF1↑ | QWK↑ | Ord-MAE↓ | Score-MAE↓ |
|---|---|---|---|---|---|---|---|
| bilstm_attn | q | 3 | 0.6559 ± 0.0219 | 0.6312 ± 0.0198 | 0.5335 ± 0.0316 | 0.4113 ± 0.0307 | 0.2263 ± 0.0131 |
| ms_attn_net | q | 3 | 0.5789 ± 0.0263 | 0.5461 ± 0.0253 | 0.5108 ± 0.0287 | 0.5107 ± 0.0278 | 0.2314 ± 0.0049 |
| transformer | q | 1 | 0.7076 | 0.6897 | 0.6459 | 0.3363 | 0.2037 |
| qdp_transformer | q | 2 | 0.5702 ± 0.0207 | 0.5312 ± 0.0250 | 0.5472 ± 0.0230 | 0.5117 ± 0.0289 | 0.2243 ± 0.0041 |

### 同模型 Seed 集成（多种子预测平均）

| 数据集 | 任务 | 模型 | 输入 | Seeds | 方法 | 主指标 |
|---|---|---|---|---|---|---|
| dtqdc | regression | bilstm_attn+ensemble | qo | 3 | mean_score | RMSE=0.1275, MAE=0.0973, R²=0.2999 |
| dtqdc | regression | ms_attn_net+ensemble | qo | 3 | mean_score | RMSE=0.1184, MAE=0.0821, R²=0.3955 |
| dtqdc | regression | qdp_transformer+ensemble | qo | 3 | mean_score | RMSE=0.1198, MAE=0.0812, R²=0.3817 |
| dtqdc | regression | transformer+ensemble | qo | 2 | mean_score | RMSE=0.1156, MAE=0.0781, R²=0.4247 |
| dtqdc | ordinal | bilstm_attn+ensemble | qo | 3 | mean_boundary_threshold | Acc=0.3971, MacroF1=0.3775, QWK=0.5893 |
| dtqdc | ordinal | ms_attn_net+ensemble | qo | 3 | mean_boundary_threshold | Acc=0.3790, MacroF1=0.3704, QWK=0.6046 |
| dtqdc | ordinal | qdp_transformer+ensemble | qo | 2 | mean_boundary_threshold | Acc=0.3850, MacroF1=0.3848, QWK=0.6193 |
| racepp | classification | bilstm_attn+ensemble | qoc | 3 | mean_prob_argmax | Acc=0.7692, MacroF1=0.7182, QWK=0.6795 |
| racepp | ordinal | ms_attn_net+ensemble | qoc | 3 | mean_boundary_threshold | Acc=0.7451, MacroF1=0.6971, QWK=0.6584 |
| racepp | ordinal | bilstm_attn+ensemble | qoc | 3 | mean_boundary_threshold | Acc=0.7703, MacroF1=0.7230, QWK=0.6853 |
| racepp | ordinal | transformer+ensemble | qoc | 2 | mean_boundary_threshold | Acc=0.8325, MacroF1=0.8139, QWK=0.7755 |
| racepp | ordinal | qdp_transformer+ensemble | qoc | 3 | mean_boundary_threshold | Acc=0.8252, MacroF1=0.8248, QWK=0.7839 |
| qdiff | classification | transformer+ensemble | q | 2 | mean_prob_argmax | Acc=0.6901, MacroF1=0.6720, QWK=0.6157 |
| qdiff | classification | bilstm_attn+ensemble | q | 3 | mean_prob_argmax | Acc=0.6550, MacroF1=0.6318, QWK=0.5110 |
| qdiff | ordinal | ms_attn_net+ensemble | q | 3 | mean_boundary_threshold | Acc=0.5819, MacroF1=0.5484, QWK=0.5103 |
| qdiff | ordinal | qdp_transformer+ensemble | q | 2 | mean_boundary_threshold | Acc=0.5848, MacroF1=0.5456, QWK=0.5684 |
| qdiff | ordinal | bilstm_attn+ensemble | q | 3 | mean_boundary_threshold | Acc=0.6667, MacroF1=0.6388, QWK=0.5283 |

### 跨架构 Stacking 集成（验证集寻优权重 + 测试集评估）

| 数据集 | 任务 | 参与架构数 | 验证集最优权重配比 | 测试集主指标 |
|---|---|---|---|---|
| dtqdc | ordinal | 5 | bilstm_attn(qo):0.159, ms_attn_net(qo):0.063, tfidf_logreg(qo):0.389, transformer(qo):0.380 | Acc=0.4646, MacroF1=0.4515, QWK=0.6589 |
| dtqdc | regression | 7 | bilstm(qo):0.023, bilstm_attn(q):0.057, bilstm_attn(qo):0.071, ms_attn_net(qo):0.259, qdp_transformer(qo):0.052, tfidf_ridge(qo):0.038, transformer(qo):0.501 | RMSE=0.1130, MAE=0.0781, R²=0.4496 |
| qdiff | classification | 6 | bilstm(q):0.214, bilstm_attn(q):0.041, bilstm_attn(qc):0.307, qdp_transformer(q):0.083, tfidf_logreg(q):0.144, transformer(q):0.211 | Acc=0.6813, MacroF1=0.6634, QWK=0.5873 |
| qdiff | ordinal | 4 | ms_attn_net(q):0.429, qdp_transformer(q):0.050, transformer(q):0.517 | Acc=0.6813, MacroF1=0.6658, QWK=0.6200 |
| racepp | classification | 5 | bilstm(qoc):0.028, bilstm_attn(qoc):0.023, qdp_transformer(qoc):0.501, tfidf_logreg(qoc):0.273, transformer(qoc):0.175 | Acc=0.8931, MacroF1=0.8902, QWK=0.8518 |
| racepp | ordinal | 6 | bilstm_attn(q):0.089, bilstm_attn(qo):0.016, bilstm_attn(qoc):0.113, ms_attn_net(qoc):0.039, qdp_transformer(qoc):0.522, transformer(qoc):0.220 | Acc=0.8607, MacroF1=0.8581, QWK=0.8221 |

<!-- RESULTS_TABLE_END -->

### 核心实验结论、消融分析与误差讨论

- **核心效果亮点（全量 68/68 runs，详见 `results/summary_table.md` / `results/summary_unseen.csv` / `results/cross_ensemble_metrics.csv`）**：
  - **RACE++（英文阅读理解，11.18 万题）**：`qdp_transformer` 分类单模型达 **Acc `0.8906` / MacroF1 `0.8876` / QWK `0.8478`**（较 DistilBERT 提升 **+7.26% Acc / +7.71% MacroF1 / +8.56% QWK**），剔除重复题干后的严格 Unseen 测试集（4,226/5,642）达 **Acc `0.8942` / MacroF1 `0.8973` / QWK `0.8567`**；跨架构 Stacking 进一步达 **Acc `0.8931` / MacroF1 `0.8902` / QWK `0.8518`**。有序任务上 `qdp_transformer`（3 seeds）达 `Acc 0.8293 ± 0.0031 / MacroF1 0.8285 / QWK 0.7878`（Score-MAE 下降 24.8%），跨架构 Stacking 刷新至 **Acc `0.8607` / MacroF1 `0.8581` / QWK `0.8221`**。
  - **DT-QDC（中文驾考题，1.49 万题）**：无预训练轻量创新网络 `ms_attn_net` 回归较经典 `bilstm_attn` 实现 RMSE `0.1295 → 0.1227`、Spearman `0.5714 → 0.6592`、Level-MacroF1 `0.2602 → 0.3882`（**+12.80%**）；3 种子集成 RMSE 达 `0.1184`（优于 `tfidf_ridge` 的 `0.1187`）。跨架构 Stacking 刷新全场最高 **RMSE `0.1130` / MAE `0.0781` / Pearson `0.6834` / Spearman `0.7259` / R² `0.4496`**；5 级有序分类 Stacking 达 **Acc `0.4646` / MacroF1 `0.4515` / QWK `0.6589`**。
  - **QDIFF（英文科学问答，2,768 训练题）**：`qdp_transformer` 分类单模型最高 **Acc `0.6842` / MacroF1 `0.6700`**（严格 Unseen 141/342 达 MacroF1 `0.5922`，领先 DistilBERT `0.5585` **+3.37%**）；DistilBERT CORAL 有序分类达 **Acc `0.7076` / MacroF1 `0.6897` / QWK `0.6459`**。
- **消融实验结论**：
  - **26 维教育心理测量特征**：在 RACE++ Ordinal（`ms_attn_net`）上，去除心理测量特征（`ms_attn_net_nopsych`）后从 `Acc 0.7358 / MacroF1 0.6830 / QWK 0.6375` 降至 `0.7118 / 0.6601 / 0.6065`，完整版带来 **+2.40% Acc / +2.29% MacroF1 / +3.10% QWK**；在 DT-QDC 回归上 Spearman 提升 **+0.0133**（`0.6592 vs 0.6459`）。
  - **多任务排序与辅助有序损失**：在 DT-QDC 回归（`ms_attn_net`）上，去除多任务损失（`ms_attn_net_nomtl`）后 Level-MacroF1 从 `0.3882` 降至 `0.3636`，完整版带来 **+2.46% Level-MacroF1** 提升。
  - **输入结构消融**：RACE++ 上 `q (0.6696) → qo (0.7067) → qoc (0.7470)` 累计提升 **+7.74% Acc / +12.76% QWK**；DT-QDC 上加入选项（`q → qo`）显著降低 RMSE（`0.1353 → 0.1295`）；QDIFF 简答题上 `q (0.6569)` 优于 `qc (0.6316)`，短参考答案会引入噪声。
- **局限性与适用边界**：
  - **`OrderedLogitHead + Balanced DRPS` 的样本均衡权衡**：在大样本均衡的 RACE++ 上 QWK 与连续分数误差大幅改善；但在小样本 QDIFF 与 5 级不均衡 DT-QDC 有序任务上，逆频率加权与 DRPS 会将预测向稀有档位偏移，使 Accuracy/MacroF1 低于纯 CORAL（DistilBERT CORAL `0.7076`、BERT CORAL `0.4519`）。
  - **DT-QDC 短文本模型互补性**：规则较固定的驾考短文本上 `bert-base-chinese` 单模型 RMSE（`0.1173`）略低于 `qdp_transformer`（`0.1228`），但与 `ms_attn_net`（占 Stacking 权重 `25.9%`）及 `qdp_transformer` 强互补，融合后压低至 `0.1130`（R² `0.4496`）。
  - **小验证集 Stacking 风险**：DT-QDC（val 1,493）与 RACE++（val 5,599）上 Stacking 全面最优；QDIFF 验证集仅 308 条，500 组 Dirichlet 权重搜索会轻度过拟合验证集（测试集 `0.6813` 略低于最优单模型 `0.7076`）。

### 补充实验：QDIFF 3-seed 配对复现（新增，来自组员 CPU 追加实验）

在同一 CPU 环境以 seed 42/43/44 配对训练 QDIFF 普通分类，比较基础 Bi-LSTM 与加入注意力后的模型（AUC 为三类一对其余宏平均，可从 `results/paired/paired.csv` 与逐题预测复算）：

| 模型 | ACC | Macro-F1 | Macro-AUC | 未见题干 ACC |
| --- | --- | --- | --- | --- |
| Bi-LSTM | 0.6647 ± 0.0138 | 0.6408 ± 0.0124 | 0.7997 ± 0.0165 | 0.6336 |
| Bi-LSTM + Attention | 0.6618 ± 0.0199 | 0.6368 ± 0.0134 | 0.8056 ± 0.0068 | 0.6217 |

三次运行**未显示注意力带来稳定的准确率提升**（Macro-AUC 略高，但 ACC/Macro-F1/未见题干 ACC 未提升）；另行训练的 **MS-AttnNet 有序分类演示权重**在 QDIFF 上 ACC 为 **0.6053**、Macro-F1 为 **0.5814**。这 7 次新训练独立于原始 68 条归档记录，复现脚本为 `scripts/paired_study.py`（会覆盖 `results/paired/`，保留原始归档请在副本运行）。

### 误差分析、置信度与逐题核对

`scripts/analyze.py` 与 `scripts/report_figures.py` 可离线重建报告图与统计（输入为归档汇总、`results/paired/` 预测与 `saved_models/` 演示权重；输出位于 `results/analysis/`），`scripts/verify_report.py` 可在 CPU 上复算报告数据，不下载完整题库、不覆盖训练记录：

- **配对逐题核对**：seed 42 时 Bi-LSTM 与 Bi-LSTM+Attn 在 QDIFF 测试集有 **33 道题**对错不同，但净差仅 **1 题**（`results/analysis/paired_outcomes.csv`）；
- **置信度分析**：QDIFF 分类演示权重最高类别概率 ≥90% 的 **149 道题**中判对 **113 道**（`results/analysis/confidence.csv`）；置信度是类别概率，不能视为考试错误率；
- **驾考回归分组**：按预测错误率分组，偏差 = 预测均值 − 实测均值（`results/analysis/regression_bins.csv`）；
- **难题复核效果**：DT-QDC 测试集第 4、5 级题共 **486 道**，按预测错误率从高到低检查前 **150 道**命中 **115 道**（命中率 76.7%，覆盖率 23.7%）；
- **输入消融案例**：两道自编题生成七种输入；学校门口一题保留选项时预计错误率 **7.45%**，删除选项后 **17.52%**（网页显示 7.4% / 17.5%），均为模型预测、无学生实测数据。

![同种子模型对照](results/analysis/overview.png)

![训练与验证损失](results/analysis/loss.png)

![误差分布与混淆矩阵](results/analysis/diagnostics.png)

![模型规模与分类表现](results/analysis/profile.png)

![模型结构图](results/analysis/architecture.png)

### Loss 曲线

<!-- LOSS_FIGURES_START -->
**dtqdc / qdp_transformer / regression / seed42**

![dtqdc / qdp_transformer / regression / seed42](results/figures/dtqdc_qdp_transformer_regression_qo_seed42.png)

**dtqdc / ms_attn_net / regression / seed42**

![dtqdc / ms_attn_net / regression / seed42](results/figures/dtqdc_ms_attn_net_regression_qo_seed42.png)

**dtqdc / transformer / regression / seed42**

![dtqdc / transformer / regression / seed42](results/figures/dtqdc_transformer_regression_qo_seed42.png)

**racepp / qdp_transformer / classification / seed42**

![racepp / qdp_transformer / classification / seed42](results/figures/racepp_qdp_transformer_classification_qoc_seed42.png)

**racepp / transformer / classification / seed42**

![racepp / transformer / classification / seed42](results/figures/racepp_transformer_classification_qoc_seed42.png)

**racepp / bilstm_attn / classification / seed42**

![racepp / bilstm_attn / classification / seed42](results/figures/racepp_bilstm_attn_classification_qoc_seed42.png)

**qdiff / qdp_transformer / classification / seed42**

![qdiff / qdp_transformer / classification / seed42](results/figures/qdiff_qdp_transformer_classification_q_seed42.png)

**qdiff / transformer / classification / seed42**

![qdiff / transformer / classification / seed42](results/figures/qdiff_transformer_classification_q_seed42.png)

**qdiff / bilstm_attn / classification / seed42**

![qdiff / bilstm_attn / classification / seed42](results/figures/qdiff_bilstm_attn_classification_q_seed42.png)

<!-- LOSS_FIGURES_END -->

### 本地验证结果（CPU 演示模型，单 seed，非最终多 seed 结果）

本地使用项目内 `.venv`（Python 3.10.11，CPU）训练了以下演示模型，权重已放在 `saved_models/`，可直接用于 EduDiff Web 应用演示；正式 68-run 多 seed / 全量创新模型结果见上方结果表。

| 数据集 | 任务 | 模型 | 输入 | Seed | 测试集指标 | 说明 |
|---|---|---|---|---|---|---|
| DT-QDC | 回归 0–1 | Bi-LSTM + Attention | qo | 42 | RMSE=0.1277, MAE=0.0976, Pearson=0.5470, Spearman=0.5750, R²=0.2969；Level-MacroF1=0.2486, Level-QWK=0.4198 | 12 epoch 上限，早停于 epoch 7（best epoch 2，val RMSE=0.1264），CPU 约 7.3 分钟 |
| QDIFF | 分类 | Bi-LSTM + Attention | q | 42 | Acc=0.6696, Macro-F1=0.6473, QWK=0.5411, Ord-MAE=0.4035 | 12 epochs（best epoch 7，val Macro-F1=0.6641），约 72 秒 |
| QDIFF | 有序分类（CORAL） | Bi-LSTM + Attention | q | 42 | Acc=0.6287, Macro-F1=0.6047, QWK=0.5042, Ord-MAE=0.4474 | 早停于 epoch 11（best epoch 6，val Macro-F1=0.6838），约 67 秒 |
| QDIFF | 有序分类（OrderedLogit） | MS-AttnNet | q | 42 | Acc=0.6053, Macro-F1=0.5814 | 组员新增演示权重（`saved_models/qdiff/ms_attn_net_ordinal_q_seed42`），可用于“试卷分析”页体验 |

**本地演示模型 Loss 曲线**（完整汇总见 `results/local_demo/summary_table.md`）：

![DT-QDC local BiLSTM+Attn loss](results/local_demo/figures/bilstm_attn_regression_qo_seed42.png)

![QDIFF local BiLSTM+Attn classification loss](results/local_demo/figures/bilstm_attn_classification_q_seed42.png)

![QDIFF local BiLSTM+Attn ordinal loss](results/local_demo/figures/bilstm_attn_ordinal_q_seed42.png)

---

## 参考资料与引用

- 组内原始工程：<https://github.com/Tony142857/AI4Edu-Question-Difficulty-Prediction>（本 README 与代码在其基础上融合组员前端与分析更新）。
- 参考代码：`karin0018/Question-Difficulty-Prediction`（<https://github.com/karin0018/Question-Difficulty-Prediction>，Apache-2.0，与 `RandolphVI/Question-Difficulty-Prediction` 同源）。
- Huang et al., *Question Difficulty Prediction for READING Problems in Standard Tests*, AAAI 2017（TACNN）.
- Qiu et al., *Question Difficulty Prediction for Multiple Choice Problems in Medical Exams*, CIKM 2019（DAN）.
- Venktesh V et al., *Auxiliary Task Guided Interactive Attention Model for Question Difficulty Prediction*, AIED 2022（QDIFF）.
- Benedetto et al., *A Survey on Recent Approaches to Question Difficulty Estimation from Text*, ACM Computing Surveys 2023.
- Thuy et al., *Ordinality in Discrete-level Question Difficulty Estimation: Introducing Balanced DRPS and OrderedLogitNN*, arXiv:2507.00736, 2025.
- Cao et al., *Rank Consistent Ordinal Regression for Neural Networks with Application to Age Estimation*（CORAL）, Pattern Recognition Letters 2020.
- Devlin et al., *BERT*; Sanh et al., *DistilBERT*; Cui et al., *Chinese-RoBERTa-wwm-ext*; He et al., *DeBERTaV3*；QDIFF 数据集与 CORAL/BERT 论文链接见 <https://arxiv.org/abs/2207.01494>、<https://arxiv.org/abs/1901.07884>、<https://arxiv.org/abs/1810.04805>。

---

## 合规与环境说明

- 本地工作严格在项目目录 `D:/desktop/item` 内进行：使用项目内 `.venv`（Python 3.10.11）；pip 缓存、临时文件、HF/Matplotlib/Torch 缓存均指向项目内 `.cache/`；未修改全局配置或安装全局依赖。
- 真实数据集与大型训练断点不纳入 Git 跟踪；Colab 云端训练产物全部保存于你个人的 Google Drive 目录 `MyDrive/QDP_AI_For_Edu/`。
