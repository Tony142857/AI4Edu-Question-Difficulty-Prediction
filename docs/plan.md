# AI 赋能智慧教育 · 题目难度预测（Question Difficulty Prediction）项目计划

> 版本：v2.0（算法全面创新 + Google Colab / Drive 断点续训版）  
> 本地工作目录：`D:/desktop/item`  
> 云端训练目录：`MyDrive/QDP_AI_For_Edu`（Google Colab GPU + Drive 持久化断点与输出）

---

## 1. 项目目标与核心升级

- **核心任务**：输入题目文本（可附选项/上下文），使用 PyTorch 预测题目难度（0–1 连续分数或有序难度等级）。
- **经典复现**：现代 PyTorch 2.x 重写 Bi-LSTM + Attention（Packed 变长序列 + Float32 掩码注意力）及 Mean / TF-IDF 基线。
- **核心算法创新（v2.0）**：
  1. **26 维教育心理测量与语言学特征工程 + 残差门控融合（`models/features.py`）**：严格遵循 `input_mode`，提取题干认知复杂度线索、干扰项相似度/迷惑度及全文阅读难度，通过 `GatedFeatureFusion` 与神经表示协同。
  2. **`MS-AttnNet`（`models/ms_attn_net.py`）**：Spatial Embedding Dropout + 并行多尺度 Masked 1D-CNN（kernels 2/3/5）+ 2 层 Packed Bi-LSTM 门控融合 + 4 头注意力池化 + Multi-Sample Dropout。
  3. **`OrderedLogitHead` + `BalancedOrdinalLoss`（`models/ordinal.py`）**：以严格递增可学习阈值实现零交叉秩一致预测，并联合边界均衡 BCE 与软化 DRPS 惩罚远距离错分。
  4. **`DifficultyRegressionLoss` + 辅助有序头多任务协同**：在连续难度回归中联合 Huber 点损失、可微批次 Pearson 相关性损失、Pairwise 排序边界损失与辅助 `OrderedLogit` 监督。
  5. **`QDP-Transformer`（`models/qdp_transformer.py`）**：选用中文 `hfl/chinese-roberta-wwm-ext` 与英文 `roberta-base`（支持 L4 原生 BF16/SDPA 满载加速，亦可经 `--encoder_name` 切换 `microsoft/deberta-v3-base`），结合顶层 4 层加权池化、Token 注意力池化（支持子词合并可视化）、心理测量特征门控融合与 LLRD 分层学习率衰减。
  6. **验证集寻优的跨架构 Stacking 集成 + 严格 Unseen 泛化评估**：在 `scripts/build_results.py` 输出 `cross_ensemble_metrics.csv` 与 `summary_unseen.csv`。
- **Colab + Drive 断点续训全链路**：`colab/QDP_Colab_Training.ipynb`、`scripts/run_colab.py`、`scripts/make_colab_bundle.py` 与 `docs/COLAB_TRAIN_GUIDE.md`，支持 Drive 自动同步数据集与 HF 缓存、epoch 级 + epoch 内定时/信号抢占断点保存与精确样本续训、`_SUCCESS.json` 完成跳过与自动清理大型优化器状态。
- **Web 系统（`app.py`）**：同时支持 `Bi-LSTM+Attention`、`MS-AttnNet`、`QDP-Transformer` 的单题/批量预测、词元注意力热力图及 26 维心理测量指标卡片。

---

## 2. 实验矩阵（`scripts/run_experiments.py`，共 6 阶段 68 runs）

| 阶段 | 内容 | Run 数 |
|---|---|---:|
| `core` | Mean / TF-IDF 基线 + Bi-LSTM + Bi-LSTM+Attention（3 seeds） | 18 |
| `improved` | CORAL 有序分类基线与 Bi-LSTM+Attention（3 seeds） | 10 |
| `innovative_rnn` | `MS-AttnNet`（回归 + 有序，3 seeds） | 12 |
| `transformer` | 经典 `bert-base-chinese` / `distilbert-base-uncased` 对照 | 9 |
| `innovative_transformer` | 旗舰 `QDP-Transformer`（`chinese-roberta-wwm-ext` / `roberta-base`，英文可切换 `deberta-v3-base`） | 12 |
| `ablation` | 输入模式消融（4）+ 心理测量特征/多任务排序损失消融（3） | 7 |

---

## 3. Colab + Drive 断点续训关键设计

1. **高速训练 + 原子备份**：Colab 本地 `/content/qdp_project` 读写速度远高于 Drive FUSE；训练过程通过 `atomic_copy_file` 将 `checkpoint.pt`、`best_model.pt`、`history.csv`、`loss_curve.png`、`_SUCCESS.json` 原子同步至 `MyDrive/QDP_AI_For_Edu/outputs/runs/`。
2. **epoch 内确定性断点**：每个 epoch 开始生成随机排列 `epoch_order`，每 `--save_every_minutes` 分钟（或 `--save_every_steps` 步、或捕获 `SIGTERM`/`SIGINT`）在优化器更新边界保存 `in_epoch=True`、`epoch_order` 与 `epoch_samples_seen`；续训时利用 `Subset(train_ds, epoch_order[epoch_samples_seen:])` 精确完成剩余样本而不重复训练。
3. **跨硬件精度自适应**：`--amp_dtype auto` 在 L4/A100 上对 `roberta-base` / `bert-base-chinese` 启用原生 BF16 + SDPA 满载加速（自动 `batch_size=32`），对 `microsoft/deberta-v3-base` 自动启用 FP32 + TF32 防 NaN；在 T4 上启用原生 FP16 及显存自适应梯度累积/Checkpointing。
4. **Drive 空间管理**：Transformer / QDP-Transformer 完成后（写出 `_SUCCESS.json`）自动清理本地及 Drive 上的大体积 `checkpoint.pt`，仅保留 `best_model.pt` 与预测/指标。

---

## 4. 验收清单

- [x] `models/features.py`、`models/ordinal.py`、`models/ms_attn_net.py`、`models/qdp_transformer.py` 实现与注册。
- [x] `utils.py`、`train.py`、`inference.py`、`app.py`、`scripts/build_results.py`、`scripts/pack_outputs.py` 升级完成，且保持 `saved_models/` 旧权重 100% 向后兼容。
- [x] `scripts/run_experiments.py`、`scripts/train_status.py`、`scripts/run_colab.py`、`scripts/make_colab_bundle.py`、`requirements-colab.txt`、`colab/QDP_Colab_Training.ipynb`、`docs/COLAB_TRAIN_GUIDE.md` 就绪。
- [x] 本地 `.venv` pytest 全量单元测试（含离线 Transformer、`MS-AttnNet`、`QDP-Transformer`、epoch 内外 + Drive 备份恢复断点续训、跨架构 Stacking、Colab 打包校验与 Notebook 格式校验）通过。
- [x] Google Drive 创建 `QDP_AI_For_Edu/` 并上传干净源码、源码压缩包、Notebook 与操作手册。
- [x] 用户在 Google Colab 运行 `QDP_Colab_Training.ipynb` 完成全量 68/68 runs 实验，已同步 `qdp_colab_outputs.zip` 至本地、生成 61 张 Loss 曲线与全部汇总/集成表并更新 `README.md`。

---

## 10. 组员前端与结果分析合并（最新版本）

在原始 68-run 实验结果与本地/Colab 训练流程基础上，合并了组员在代码托管平台提交的前端与误差分析更新：

- **EduDiff 前端界面**：`interface.py` / `interface.css` / `paper.py` / `.streamlit/config.toml` / `start.bat`，新增“试卷分析”页面（整卷难度分布、困难题目标占比、优先复核题目、HTML 报告导出）与统一墨绿主题、离线 SVG 插画、会话内预测记录；`app.py` 导航为：单题预测 / 批量预测 / 试卷分析 / 实验看板 / 模型与数据；
- **数据与接口修正**：QDIFF QA-data 总条目修正为 3,418（2,768 + 308 + 342，原文档 3,142 为笔误）；`train.py` / `data_pipeline/load_dataset_bundle` 新增 `--file_path` 自定义 CSV 读取与校验；
- **追加实验与分析**：`scripts/paired_study.py`（QDIFF 3-seed Bi-LSTM vs Bi-LSTM+Attn 配对复现）、`scripts/analyze.py`、`scripts/report_figures.py`、`scripts/verify_report.py`；新增 `results/paired/`、`results/analysis/`、`docs/screens/` 与 `docs/paper_*.csv`；
- **新增演示权重**：`saved_models/qdiff/ms_attn_net_ordinal_q_seed42/`（QDIFF MS-AttnNet 有序分类，ACC 0.6053 / Macro-F1 0.5814）；
- **测试**：新增 `tests/test_delivery.py`（自定义 CSV 与打包模型推理验收）与 `tests/test_paper.py`（试卷分析分组/HTML 转义），`tests/test_pipeline.py` 补充了 L4 默认参数单元测试的离线桩。

