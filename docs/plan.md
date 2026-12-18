# AI 赋能智慧教育 · 题目难度预测（Question Difficulty Prediction）项目计划

> 版本：v1.0（需求确认后固化）  
> 本地工作目录：`D:/desktop/item`  
> 分工：全部代码、数据、训练与验证均在本机项目目录 `D:/desktop/item` 内完成；正式实验使用本地 NVIDIA GPU（RTX 4060 Laptop 8GB，CUDA 版 PyTorch 安装于项目 `.venv`），CPU 作为回退，训练输出写入本地 `results/runs/`。

---

## 1. 项目目标与范围

- **核心任务**：输入题目文本（可附选项/上下文），使用 PyTorch 预测题目难度（0–1 连续分数或有序等级）。
- **实现思路**：现有代码复现/改进 + 多数据集对比实验 + Web 端展示。
- **核心复现模型**：Bi-LSTM + Attention（参考 TARNN/TACNN 的建模思想，用现代 PyTorch 2.x 重写）。
- **改进方向**：
  1. 有序分类损失 CORAL（利用难度等级的顺序信息）；
  2. Transformer 微调（中文 `bert-base-chinese`，英文 `distilbert-base-uncased`）；
  3. 多随机种子集成（回归平均分数、分类/有序平均概率后取 argmax）；
  4. 输入模式消融（题干 / 题干+选项 / 题干+选项+上下文；QA-data 加答案）。
- **Web 展示**：Streamlit 应用，含单题预测、批量预测、注意力可视化、实验看板、模型与数据集说明。
- **本地训练**：提供 `scripts/local_env.py`（环境检查 + 项目内 CUDA 版 PyTorch 安装）、`scripts/run_local.py`（分阶段一键训练/日志/防休眠/可选汇总）、`scripts/train_status.py`（进度查看）与 `scripts/run_experiments.py`（实验矩阵）；输出写入本地 `results/runs/`，支持已完成跳过、未完成自动续训与单 run 失败不阻塞。

---

## 2. 数据集方案

### 2.1 选择结果

| 数据集 | 语言/领域 | 规模（train/val/test） | 标签 | 用途 |
|---|---|---|---|---|
| **DT-QDC** | 中文驾考理论题 | 11,944 / 1,493 / 1,496（共 14,933） | `wrongRate` ∈ [0,1]（连续）；`difficulty` 1–5（有序等级） | 主回归任务（0–1）；辅 5 级有序分类 |
| **RACE++**（RACE + RACE-C） | 英文阅读理解选择题 | 100,568 / 5,599 / 5,642（共 111,809；清洗后文献口径约 106,210） | 3 个有序等级：middle=0 / high=1 / college=2 | 3 级分类 + CORAL 有序分类；输入模式消融 |
| **QDIFF Science QA（QA-data）** | 英文科学问答 | 2,768 / 308 / 342（共 3,142） | `DifficultyFromAnswerer`：easy/medium/hard | 3 级分类 + CORAL；小数据快速验证；加答案消融 |
| **Sample（合成）** | 中英混合 | 18 / 6 / 6（共 30） | 0–1 合成难度 + 3 级 | 冒烟测试、格式示例、Web 演示；不代表真实分布 |

### 2.2 许可与合规

- **DT-QDC**：仅限非商业研究；不得复制、再分发或商用。仓库只放合成样例，真实数据由 `scripts/download_data.py` 从原始 GitHub 下载，不随仓库提交。
- **RACE / RACE-C**：RACE 仅限非商业研究；RACE-C 遵循原数据集研究用途条款。通过 Hugging Face（`ehovy/race`、`tasksource/race-c`）下载，支持 `hf-mirror.com` 回退。
- **QDIFF AIED'22**：原仓库未声明显式 license；仅引用下载，不再分发。
- **Sample**：本仓库 `scripts/make_sample.py` 自行生成的合成数据，可自由使用。
- 不将真实数据集的原始/处理后数据提交仓库；`.gitignore` 忽略 `data/`（除 `data/sample.csv` 通过 `git add -f` 强制跟踪）。

### 2.3 统一数据格式

`data/processed/<dataset>/{train,val,test}.csv` 与 `meta.json`：

```
id, question, options, context, label, class_label, class_name, split, source
```

- `options`：选项以 `" || "` 分隔；空字符串表示无选项。
- `context`：RACE++ 为阅读文章；QDIFF 为参考答案（仅用于 `qc` 消融）；DT-QDC 为空（不使用解析/统计字段，避免泄漏）。
- `label`：连续目标；DT-QDC 为真实 `wrongRate`（0–1）；等级数据集的 `label = class_label/(K-1)`。
- `class_label`：0 开始的类别索引（用于分类/有序任务）。
- `meta.json`：类别名、`class_score_centers`（训练集各类别 `label` 均值）、`label_thresholds`（相邻中心中点，用于把回归分数映射到等级）、划分统计、许可与引用信息。

### 2.4 数据泄漏控制

- DT-QDC 不使用 `trueCount / falseCount / explain / wrongRate` 等非文本列作为特征；仅用题干+选项。
- 划分使用各数据集官方划分（RACE++ 由 RACE / RACE-C 官方划分合并）。
- 预处理与模型选择只使用 train/val；test 仅在最终评估时使用一次。
- 注意力权重仅用于展示模型关注词元，不作为因果解释。

---

## 3. 模型与训练方案

### 3.1 模型清单

| 名称 | 说明 |
|---|---|
| `mean` | 均值回归 / 多数类分类 |
| `tfidf_ridge` | TF-IDF（word/char 混合 tokenizer，1–2gram）+ Ridge（回归） |
| `tfidf_logreg` | TF-IDF + LogisticRegression（class_weight=balanced；分类/有序基线） |
| `bilstm` | Embedding + Bi-LSTM + masked mean/max pooling（无注意力，消融对照） |
| `bilstm_attn` | Embedding + Bi-LSTM + masked additive attention + mean/max pooling + MLP；支持回归/分类/CORAL 有序头 |
| `transformer` | AutoTokenizer + AutoModel（masked mean pooling）+ 任务头；中英文分别配置编码器 |

输出头：
- 回归：1 个 logit + sigmoid → [0,1]；
- 分类：K 个 logits + CrossEntropy；
- 有序（CORAL）：K−1 个 logits；目标 `target_j = 1[y > j]`，BCEWithLogits 损失；预测 `sum(sigmoid(logit)>0.5)`；近似类别概率由累计边界概率差分并归一化用于展示/集成。

### 3.2 默认超参数

| 项 | Bi-LSTM / Attention | Transformer |
|---|---|---|
| Embedding / 预训练 | 128 维，从训练集词表训练（`max_vocab=30000`，`min_freq=2`） | 中文 `bert-base-chinese`；英文 `distilbert-base-uncased` |
| 隐层 | Bi-LSTM 2 层，hidden=128，dropout=0.3 | dropout=0.1 |
| 最大长度 | DT-QDC 128；RACE++ 256；QDIFF 128 | 同左 |
| Epochs | DT-QDC 12；RACE++ 8；QDIFF 12 | DT-QDC 4；RACE++ 3；QDIFF 5 |
| Batch size | 64（RACE++ 默认 64；冒烟可调） | 16 |
| 优化器 | AdamW，lr=1e-3，wd=1e-4 | AdamW，lr=2e-5，wd=0.01 |
| 调度 | 线性 warmup(10%) + 线性衰减（按 step） | 同左 |
| 监控/早停 | 回归 `rmse`（最小）；分类/有序 `macro_f1`（最大）；patience=5 | 同左 |
| 其他 | grad_clip=1.0；CUDA 自动 AMP(fp16)；固定 seed | 同左 |

样本平衡：RACE++ 默认对训练集按类别下采样至最小类样本量（约 38,106 条），val/test 保持官方全量。

### 3.3 评价指标

- **回归（0–1）**：RMSE、MAE、Pearson、Spearman、R²；另把预测分数按阈值映射到等级，报告 `level_accuracy / level_macro_f1 / level_qwk`。
- **分类 / 有序分类**：Accuracy、Macro-F1、Weighted-F1、QWK、Balanced Accuracy、Ordinal MAE；另报告映射分数与真实 0–1 `label` 的 `score_mae / score_rmse`。
- **多 seed**：主模型 3 个 seed（42/43/44）报告 mean ± std；并提供 Seed 集成结果（回归平均分数；分类平均类别概率后 argmax；有序平均累计边界概率、单调化后按 0.5 阈值计数）。

### 3.4 关键正确性保障

- Bi-LSTM 统一使用 `pack_padded_sequence`/`pad_packed_sequence`，右侧 padding 不会污染反向 LSTM 隐状态，且训练/推理一致；masked mean/max 与 masked attention 排除 padding 位置。
- 混合精度（AMP fp16）下 attention 的 masking/softmax 在 float32 计算（避免 fp16 无法表示 -1e9 导致溢出）；分类/回归损失在 float32 计算，CUDA fp16 路径已验证。
- 回归损失（MSE/Huber）在损失函数内先施加 sigmoid，与评估/推理解码一致；BCE 回归使用 `BCEWithLogitsLoss` 并直接对 logit 解码。
- CORAL 目标构造为 `target_j = 1[y > j]`（j=0..K−2），预测为累计边界概率超过 0.5 的个数；近似类别概率经过单调化、非负截断与归一化。
- 预测阶段仅加载 `best_model.pt`（按验证集主指标选择；加载前校验 state_dict 结构与形状，损坏时用当前模型保存兜底）；测试集只在最终评估时使用一次；每个 epoch 原子保存 `checkpoint.pt`（模型/优化器/调度器/AMP scaler/epoch/best/best epoch 的 val_metrics/历史/早停计数/RNG），恢复时将优化器状态张量迁移到当前设备并校验配置一致性（不一致/损坏时自动丢弃旧 checkpoint 重跑该 run）；早停已结束时续训不再额外训练 epoch，直接补做测试评估；最终 `metrics.json` 的 `best_epoch`/`val_metrics` 以实际加载的 `best_model.pt` 为准；最终产物原子写入并在最后写 `_SUCCESS.json`。
- 神经网络与 TF-IDF 基线输入保持一致：TF-IDF 也只使用前 `max_len` 个 token（避免 RACE++ 长文章 + bigram 出现不公平对比与内存峰值）。
- 推理 `Predictor` 按 checkpoint 保存的 `model_kwargs`（包括 `use_attention`）与词表/输入模式重建模型，保证 `bilstm` 与 `bilstm_attn` 均可独立加载。

---

## 4. 实验矩阵（`scripts/run_experiments.py`，共 41 个 run）

### 4.1 `core`（18 runs）
- DT-QDC：mean、tfidf_ridge（各 1）；bilstm regression（seed42）；bilstm_attn regression（3 seeds）。
- RACE++：mean、tfidf_logreg（各 1）；bilstm classification（seed42）；bilstm_attn classification（3 seeds）。
- QDIFF：mean、tfidf_logreg（各 1）；bilstm classification（seed42）；bilstm_attn classification（3 seeds）。

### 4.2 `improved`（10 runs）
- DT-QDC 5 级有序：tfidf_logreg ordinal（seed42）；bilstm_attn ordinal（3 seeds）。
- RACE++ 3 级有序：bilstm_attn ordinal（3 seeds）。
- QDIFF 3 级有序：bilstm_attn ordinal（3 seeds）。

### 4.3 `transformer`（9 runs）
- DT-QDC：transformer regression ×2 seeds；transformer ordinal ×1 seed。
- RACE++：transformer classification ×1 seed；transformer ordinal ×2 seeds。
- QDIFF：transformer classification ×2 seeds；transformer ordinal ×1 seed。

### 4.4 `ablation`（4 runs）
- DT-QDC：bilstm_attn regression，`input_mode=q`（仅题干）对比 `qo`。
- RACE++：bilstm_attn ordinal，`input_mode=q`、`qo` 对比 `qoc`。
- QDIFF：bilstm_attn classification，`input_mode=qc`（题干+答案）对比 `q`。

> 运行脚本支持 `--stage`、`--datasets`、`--models` 过滤；已完成 run 自动跳过；有 `checkpoint.pt` 的未完成 run 自动 `--resume`；单个 run 失败默认不阻塞同阶段其余 run（最后汇总 failed runs，`--fail_fast` 可关闭该行为）；`scripts/train_status.py` 可随时查看各阶段 completed/in_progress/pending 进度；`--force` 会禁用已完成跳过并重跑匹配范围内的所有 run，请谨慎使用（或删除单个 run 目录后重跑对应阶段）。

---

## 5. 工程结构与关键文件

```
item/
├── AGENTS.md / request.md
├── README.md
├── docs/
│   ├── plan.md                 # 本计划
│   └── LOCAL_TRAIN_GUIDE.md    # 本地 GPU/CPU 训练操作手册
├── requirements.txt            # 本地完整依赖（torch 放宽版本；CUDA 版由 local_env.py 安装）
├── .gitignore / .streamlit/config.toml
├── data/
│   ├── sample.csv              # 合成样例（30 条）
│   ├── raw/                    # 下载的原始数据（gitignored）
│   └── processed/              # 统一格式数据与 meta.json（gitignored）
├── data_pipeline/              # 注册表/下载/清洗/统一格式/加载
├── models/                     # BiLSTM(+Attention)、Transformer、CORAL
├── utils.py                    # 缓存目录、tokenizer、指标、绘图、IO
├── inference.py                # 模型发现与推理（Web 复用）
├── train.py                    # 统一训练/评估入口（baseline + 神经网络）
├── app.py                      # Streamlit Web 应用
├── scripts/
│   ├── make_sample.py          # 生成合成 sample.csv
│   ├── download_data.py        # 下载原始数据（项目内）
│   ├── prepare_data.py         # 转统一格式
│   ├── eda.py                  # EDA 报告
│   ├── local_env.py            # 本地环境检查 + 项目内安装 CUDA 版 PyTorch
│   ├── run_local.py            # 本地训练一键入口（GPU/CPU、日志、防休眠）
│   ├── train_status.py         # 进度查看
│   ├── run_experiments.py      # 实验矩阵执行（支持跳过/续训）
│   ├── build_results.py        # 汇总表格/集成/图表 + 更新 README
│   └── pack_outputs.py         # 实验输出轻量打包（可选）
├── saved_models/               # 本地演示权重
├── results/                    # 实验结果/图表/汇总
└── tests/test_pipeline.py      # pytest 冒烟测试
```

### 5.1 关键工程特性
- 所有缓存（HF、Matplotlib、Torch、pip 缓存、临时文件）通过代码/环境变量指向项目内 `.cache/`，不污染全局目录；本地使用项目内 `.venv`（Python 3.10.11）。
- 兼容 Python 3.10–3.13、PyTorch 2.x；不使用 TensorFlow/torchtext；本地 GPU 使用项目 `.venv` 内安装的 CUDA 版 torch（`scripts/local_env.py --install_cuda`），无 CUDA 时自动回退 CPU。
- 断点续训与完成标记：每个 epoch 结束原子保存 `checkpoint.pt`（模型/优化器/调度器/AMP scaler/epoch/best/best epoch 的 val_metrics/历史/早停计数/RNG；**含 Transformer，默认开启**），`best_model.pt`/`history.csv`/`loss_curve.png`/`metrics.json`/`predictions_test.csv`/`model_card.json` 均采用临时文件 + `os.replace` 原子替换；全部产物写完后最后写入 `_SUCCESS.json`。已完成 run 自动跳过不重复训练；中断 run 自动 `--resume`，测试前中断时跳过 epoch 仅补评估，早停后中断不会多训 epoch；`--no-save_full_checkpoint`/`--no_transformer_checkpoint` 仅作为关闭续训的可选项（不推荐）。
- 本地结构化运行：`local_env.py` 环境检查/安装 CUDA torch → `run_local.py --stage core/improved/transformer/ablation` 分阶段训练（每 run 每 epoch 原子 checkpoint，已完成跳过，未完成自动续训，单 run 失败不阻塞其余 run）→ `train_status.py` 查看进度 → `build_results.py --update_readme` 汇总并更新 README；日志写入 `results/logs/`。
- checkpoints 包含 `config` 与 `vocab`，`best_model.pt` 可被 `inference.Predictor` 独立加载；`baseline_model.joblib` 也采用原子保存；最终评估读取损坏的 `best_model.pt` 时有校验与兜底。
- 每次 run 输出：`metrics.json`、`config.json`、`model_card.json`、`history.csv`、`loss_curve.png`、`predictions_test.csv`（含类别概率/边界概率，供集成与误差分析）；基线额外含 `baseline.json` / `baseline_model.joblib`；完成后写入 `_SUCCESS.json`。
- 结果汇总：`scripts/build_results.py` 生成 `summary_all_runs.csv`、`summary_mean_std.csv`、`summary_table.md`、`ensemble_metrics.csv`、`ensemble_table.md`、`figures/`，并用标记自动更新 README 的结果表与 Loss 曲线。
- 结果打包：`scripts/pack_outputs.py` 可选地把每 run 的指标/日志/预测/曲线/小权重（Bi-LSTM 等 `best_model.pt`）打包为 zip，默认跳过大型 Transformer 权重与完整 checkpoint，便于备份/提交。

---

## 6. Web 应用设计（`app.py`）

1. **单题预测**：选择已保存模型 → 输入题干、选项（按需）、上下文（按需）→ 输出 0–1 难度分、等级（中/英文）、置信度/概率条；Bi-LSTM+Attention 模型提供词元注意力高亮与 Top-15 权重柱状图；CORAL 模型显示有序边界概率。
2. **批量预测**：下载模板 CSV → 上传（utf-8/utf-8-sig/gb18030 自适应）→ 批量推理（最多 5000 行）→ 展示结果表与等级分布 → 下载 CSV。
3. **实验看板**：读取 `results/` 汇总表、集成结果、Loss 曲线、数据集概览；无结果时给出运行指引。
4. **模型与数据**：任务/模型/指标说明、三个数据集简介、许可/引用与局限性声明。

模型自动发现：扫描 `saved_models/**/model_card.json` 与 `results/runs/**/model_card.json`（仅 `loadable_in_app=true` 且有可加载权重文件的卡片）。

---

## 7. 本地验证计划与验收

### 7.1 已完成/待执行检查
- [x] 项目内 `.venv`（Python 3.10.11）与依赖安装（torch、transformers、streamlit 等）；本地 GPU 环境需按 README 运行 `scripts/local_env.py --install_cuda` 安装 CUDA 版 PyTorch。
- [x] 三个真实数据集 + 合成样例下载、统一格式转换与统计校验。
- [x] pytest 单元/冒烟测试（tokenizer、指标、数据准备、baseline、Bi-LSTM 三种任务、Predictor、续训、完成标记跳过/回填、配置不一致自动重跑、CORAL 集成、App 冒烟等；当前 21 passed + 1 skipped，可选 tiny Transformer 离线缓存 2 passed）；多轮独立核查完成。
- [x] 真实数据小样本训练验证 + 全量 DT-QDC / QDIFF 本地演示模型（CPU，供 Web 演示与本地结果留档）。
- [x] `run_experiments.py` dry-run 与跳过/续训逻辑验证；`build_results.py` 与 `pack_outputs.py` 流程验证。
- [x] 本地 Streamlit 应用启动与页面功能验证（AppTest 页面无异常 + 本地 HTTP 200 检查 + 单题/模型切换交互测试）。
- [x] 已移除 Colab 专用文件（Notebook、COLAB_GUIDE、requirements-colab、上传包与上传脚本），改为本地 GPU/CPU 训练流程。
- [x] README 框架完整（含项目简介、数据链接/许可、运行步骤、本地 GPU/CPU 训练流程、耗时预估、实验矩阵、结果表与 Loss 图占位标记、引用与局限性）。
- [ ] 本地 GPU 正式实验完成后运行 `scripts/build_results.py --update_readme`，填充正式结果表与 Loss 图并做误差分析（下一阶段）。

### 7.2 最终完成标准
- 本地按 README 可从零完成：安装 → 数据准备 → 小样本训练 → Streamlit 启动 → pytest 通过。
- 用户按 `docs/LOCAL_TRAIN_GUIDE.md` 运行 `scripts/local_env.py --install_cuda` 与 `scripts/run_local.py --stage ...`，结果直接写入本地 `results/runs/`。
- 本地运行 `python scripts/build_results.py --update_readme` 后，README 自动包含 3 个数据集 × 多模型对比表（mean ± std）、Seed 集成结果与 Loss 曲线。
- 仓库不包含大数据集；原始数据/权重下载或生成均位于项目目录内。

---

## 8. 风险与缓解

| 风险 | 缓解措施 |
|---|---|
| 数据集许可限制 | 只放合成 sample；真实数据脚本下载；README 注明许可与引用 |
| 本地训练中断（Ctrl+C / 关机 / 崩溃） | `_SUCCESS.json` 完成标记跳过已完成 + 全模型（含 Transformer）每 epoch 原子 checkpoint 自动续训；`train_status.py` 查看进度；单 run 失败不阻塞其余 run；重跑同一命令即可继续 |
| 当前 `.venv` 为 CPU 版 torch / 驱动不兼容 | `scripts/local_env.py` 检查并给出提示；`--install_cuda` 在项目 `.venv` 内安装 CUDA 版 PyTorch（缓存/临时文件在项目 `.cache/`）；`--device auto` 无 CUDA 时回退 CPU；失败可换 cu128 wheel |
| GPU 显存不足（8GB） | 默认与参数适配（Transformer batch 16、max_len 256/128）；OOM 时 `--batch_size 8/4` 重跑（配置不一致自动从 epoch 1 重启该 run）；TF-IDF 输入按 `max_len` 截断 |
| 本地 vs 平台分词差异 | Bi-LSTM 用自研正则 tokenizer；Transformer 用各自官方 tokenizer；配置随 checkpoint 保存 |
| DT-QDC 标签偏态/长尾 | 使用 MAE/Spearman/R² 多指标 + 分层等级指标；报告分布；不篡改原始标签 |
| RACE++ 类别不均衡 | 训练集平衡下采样 + Macro-F1/QWK/Balanced Accuracy + 可选 class_weight |
| 显存/内存不足 | Transformer batch 16、max_len 256、DistilBERT 默认英文；TF-IDF 基线输入按 `max_len` 截断避免长文章 bigram 内存峰值；可调小 batch_size / 换 `hfl/rbt3`；梯度裁剪 |
| 数据/权重误提交 | `.gitignore` 忽略 data/、.cache、.venv；pack 脚本过滤大文件 |
| Web 无权重时无法演示 | 已训练本地 DT-QDC/QDIFF 演示权重放 `saved_models/`；无权重时给出明确指引 |

---

## 9. 后续协作流程（本轮之后）

1. **本轮（本地，已完成）**：完成本地 GPU/CPU 训练流程改造、环境检查/安装脚本、本地一键训练入口、进度脚本、文档更新与测试；移除 Colab 专用文件。
2. **用户（本地 GPU）**：运行 `.venv/Scripts/python.exe scripts/local_env.py --install_cuda` 安装 CUDA 版 PyTorch → `scripts/local_env.py` 确认 CUDA 可用 → 按阶段运行 `scripts/run_local.py --stage core/improved/transformer/ablation`（或 `--stage all --finalize`）。
3. **助手（下一轮）**：根据 `results/runs/` 的本地实验结果检查指标、补全 README 结果表/Loss 图/实验分析、误差分析、最终合规汇报，并给出提交建议。
