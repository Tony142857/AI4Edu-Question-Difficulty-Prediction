# 本地 GPU / CPU 训练操作手册

> 适用项目：`D:/desktop/item`（AI 赋能智慧教育 · 题目难度预测）
> 本版本已移除 Colab 依赖，全部训练在本机完成：**NVIDIA GeForce RTX 4060 Laptop 8GB** + **Intel i7-14650HX（16 核 / 24 线程）** + **31.7 GB 内存**。
> 当前项目 `.venv` 为 Python 3.10.11，初始安装的是 **CPU 版 torch（`2.14.1+cpu`）**；进行 GPU 训练前必须先按第 1 节安装 CUDA 版 PyTorch。

---

## 1. 安装 CUDA 版 PyTorch（只需一次）

```bash
cd D:/desktop/item
.venv/Scripts/python.exe scripts/local_env.py --install_cuda
```

- 该命令在**项目内 `.venv`** 中安装 `torch==2.14.1+cu130`（wheel 约 2 GB，与本机驱动 CUDA 13.4 兼容）；
- `PIP_CACHE_DIR`、`TMP`、`TEMP` 全部指向项目 `.cache/`，不污染用户目录或全局环境；
- 如下载中断，直接重新运行同一命令可继续；如版本不可用可改用：

```bash
.venv/Scripts/python.exe scripts/local_env.py --install_cuda \
  --torch_spec "torch==2.11.0+cu128" --index_url https://download.pytorch.org/whl/cu128
```

安装完成后检查环境：

```bash
.venv/Scripts/python.exe scripts/local_env.py
```

应看到类似输出：

```text
PyTorch          : 2.14.1+cu130 | CUDA 编译版本: 13.0 | CUDA 可用: True
GPU 0            : NVIDIA GeForce RTX 4060 Laptop GPU | 显存 8.0 GB（可用 7.x GB）| Compute Capability [8, 9]
data/processed   : dtqdc OK / racepp OK / qdiff OK / sample OK
```

> 如果没有 GPU 或暂不安装 CUDA 版，也可以继续用 CPU 训练：`run_local.py --device auto` 会自动回退 CPU，但 Transformer 阶段会非常慢（不建议）。

---

## 2. 数据准备（当前已就绪，可跳过）

项目已有 `data/processed/{dtqdc,racepp,qdiff,sample}`（统一 CSV + `meta.json`），校验行数：

| 数据集 | train / val / test |
|---|---|
| DT-QDC | 11,944 / 1,493 / 1,496 |
| RACE++ | 100,568 / 5,599 / 5,642 |
| QDIFF | 2,768 / 308 / 342 |
| Sample | 18 / 6 / 6 |

如需从 `data/raw/` 重新生成：

```bash
.venv/Scripts/python.exe scripts/prepare_data.py --datasets dtqdc racepp qdiff sample
```

如 `data/raw/` 缺失（重新下载到项目内 `data/raw/`）：

```bash
.venv/Scripts/python.exe scripts/download_data.py --datasets dtqdc racepp qdiff
# 访问 Hugging Face 慢/失败时：
.venv/Scripts/python.exe scripts/download_data.py --datasets racepp --hf_endpoint https://hf-mirror.com
```

---

## 3. 分阶段训练（推荐）

完整实验矩阵 41 个 run，分为 4 个阶段。建议按顺序执行，每完成一个阶段会自动打印 `[summary]` 与当前进度：

```bash
.venv/Scripts/python.exe scripts/run_local.py --stage core        # 18 runs
.venv/Scripts/python.exe scripts/run_local.py --stage improved    # 10 runs
.venv/Scripts/python.exe scripts/run_local.py --stage transformer # 9 runs
.venv/Scripts/python.exe scripts/run_local.py --stage ablation    # 4 runs

# 或一键运行全部 + 结束后自动汇总结果并更新 README
.venv/Scripts/python.exe scripts/run_local.py --stage all --finalize
```

`run_local.py` 会自动完成：

- 环境检查（torch / CUDA / GPU 显存 / 内存 / 磁盘 / data/processed 行数）；
- 设备选择：`--device auto`（默认）→ 有 CUDA 用 GPU，否则 CPU；也可 `--device cuda` / `--device cpu`；
- 终端实时输出 + 日志写入 `results/logs/train_YYYYmmdd_HHMMSS.log`；
- 每个阶段内部调用 `scripts/run_experiments.py`：跳过已完成 run、自动续训未完成 run、单 run 失败不阻塞其余 run；
- 阶段结束后自动打印 `scripts/train_status.py` 进度；
- Windows 下默认阻止系统休眠（`--no-keep_awake` 可关闭）。

### 常用子集 / 补跑 / 降显存

```bash
# 只跑某个数据集的 Transformer，并把 batch size 降到 8（8GB 显存不足时）
.venv/Scripts/python.exe scripts/run_local.py --stage transformer --datasets dtqdc --batch_size 8

# 只跑某个模型
.venv/Scripts/python.exe scripts/run_local.py --stage core --models bilstm_attn

# 先看将执行的命令与 run 列表（不训练）
.venv/Scripts/python.exe scripts/run_local.py --stage all --dry_run
.venv/Scripts/python.exe scripts/run_experiments.py --stage all --list

# 强制重跑已完成 run（谨慎！先用 --datasets/--models/--stage 限定范围，或直接删除对应 run 目录）
.venv/Scripts/python.exe scripts/run_local.py --stage ablation --force

# 保留已完成 Transformer run 的大 checkpoint（默认完成后自动删除以省磁盘）
.venv/Scripts/python.exe scripts/run_local.py --stage transformer --keep_final_checkpoint
```

> 注意：`--max_samples` / `--epochs` 仅用于冒烟测试，会把小样本结果写入并标记为正式 run 名；正式实验不要加这两个参数（脚本会打印 `[warn]` 提示）。如需冒烟，请额外加 `--output_root results/smoke_runs` 写到单独目录。

### 底层命令（可选）

```bash
# 单 run 训练
.venv/Scripts/python.exe train.py --dataset dtqdc --model bilstm_attn --task regression --seed 42 \
  --out_dir results/runs/dtqdc_bilstm_attn_regression_qo_seed42

# 实验矩阵（自动加 --resume）
.venv/Scripts/python.exe scripts/run_experiments.py --stage core --output_root results/runs --device auto
```

---

## 4. 断点续训与完成标记

每个 run 目录包含：

```text
results/runs/<run_name>/
├── checkpoint.pt        # 每 epoch 原子保存：模型/优化器/调度器/AMP scaler/epoch/best/best_val_metrics/历史/早停计数/RNG
│                        # （已完成 Transformer run 会自动删除该大文件；--keep_final_checkpoint 可保留）
├── best_model.pt        # 验证集主指标最优模型
├── history.csv          # 每 epoch 的 loss 与验证指标
├── loss_curve.png       # Loss 曲线
├── metrics.json         # 测试集指标 + best_epoch/val_metrics + 设备环境等
├── predictions_test.csv # 测试集预测（含概率/边界概率）
├── config.json / model_card.json
└── _SUCCESS.json        # 所有产物写完后的完成标记（最后写入）
```

- **中断/关机/崩溃后**：重新运行同一命令（`run_local.py` 或 `run_experiments.py`）即可；已完成 run 自动 `SKIP`，未完成 run 自动 `--resume` 从下一个 epoch 继续，最多损失当前未完成的 epoch；
- **早停后中断**：续训检测到早停计数已耗尽，直接补做测试评估，不会多训 epoch；
- **测试评估阶段中断**：续训直接加载 `best_model.pt` 补写 `metrics.json` / `predictions_test.csv` / `model_card.json` / `_SUCCESS.json`；
- **配置变更**（如降低 `batch_size`）：续训检测到 checkpoint 配置不一致时自动丢弃旧 checkpoint 从 epoch 1 重跑该 run，其余已完成 run 不受影响；
- 基线（Mean / TF-IDF）无 epoch checkpoint，若中断仅该基线 run 重跑（通常数秒）。
- 查看进度：

```bash
.venv/Scripts/python.exe scripts/train_status.py
.venv/Scripts/python.exe scripts/train_status.py --verbose
```

---

## 5. 耗时预估

硬件：RTX 4060 Laptop 8GB（CUDA 版 PyTorch + AMP fp16）+ i7-14650HX + 31.7GB RAM。

| 阶段 | 内容 | 预计耗时 |
|---|---|---:|
| `core` | Mean / TF-IDF 基线 + 三个数据集 Bi-LSTM / Bi-LSTM+Attention（18 runs） | 约 55–70 分钟 |
| `improved` | CORAL 有序分类（10 runs） | 约 25–35 分钟 |
| `transformer` | 中文 BERT（DT-QDC）+ 英文 DistilBERT（RACE++ / QDIFF）（9 runs） | 约 60–100 分钟 |
| `ablation` | 输入模式消融（4 runs） | 约 13–17 分钟 |
| **全部** | **41 runs** | **约 2.5–4 小时** |

说明：

- 已包含早停造成的 epoch 波动、每 epoch checkpoint 写入与测试评估；首次 Transformer 阶段还需下载 `bert-base-chinese`（约 0.4 GB）与 `distilbert-base-uncased`（约 0.27 GB），视网络额外 2–15 分钟；网络慢时加 `--hf_mirror`（`HF_ENDPOINT=https://hf-mirror.com`），模型缓存在项目 `.cache/huggingface`，之后加载优先使用本地缓存（离线可用）；
- 若没有安装 CUDA 版 PyTorch 只能 CPU 训练：`core` 约 8–12 小时、`improved` 约 4–6 小时，Transformer 阶段约 25–40 小时以上（不推荐），因此正式训练前请先运行 `scripts/local_env.py --install_cuda`；
- 实际时间会随早停触发轮数、GPU 当前占用（当前桌面/浏览器可能占用显存）、磁盘速度与模型下载速度波动。

---

## 6. 常见问题

**A. `CUDA 不可用` / `torch.cuda.is_available()` 为 False**

```bash
.venv/Scripts/python.exe scripts/local_env.py --install_cuda
.venv/Scripts/python.exe scripts/local_env.py   # 确认 CUDA 可用: True
```

如仍为 False：检查 NVIDIA 驱动版本是否支持所选 CUDA 版本；可改用 cu128 wheel（见第 1 节）；或先 `--device cpu` 训练基线与 Bi-LSTM。

**B. 显存不足（CUDA out of memory）**

降低 batch size 后重跑同一命令即可（未完成的 Transformer run 会检测到配置不一致自动从 epoch 1 重跑该 run，其余已完成 run 自动跳过）：

```bash
.venv/Scripts/python.exe scripts/run_local.py --stage transformer --batch_size 8
# 仍不足时再降到 4
```

**C. Hugging Face 模型下载慢或失败**

```bash
.venv/Scripts/python.exe scripts/run_local.py --stage transformer --hf_mirror
# 或先设置环境变量再运行：
#   PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
#   bash:       export HF_ENDPOINT=https://hf-mirror.com
```

下载一次后缓存在项目 `.cache/huggingface`，之后本地加载优先使用缓存，不再依赖网络。

**D. 训练中途关机 / Ctrl+C 了怎么办？**

重新运行之前那条 `run_local.py` 命令即可：已完成 run 跳过，未完成 run 自动续训；用 `scripts/train_status.py` 查看 `completed / in_progress / pending`。阶段内单个 run 失败不会阻塞其余 run，最后会列出 `[failed runs]`，修复后重跑同一命令即可。

**E. 想只重跑单个 run**

删除 `results/runs/<run_name>/` 整个目录后重新运行包含该 run 的阶段即可（其他已完成 run 仍会跳过）。不建议随意 `--force`（会重跑整个阶段）。

**F. 结果在哪里？**

- 每个 run 的指标/预测/曲线：`results/runs/<run_name>/`；
- 训练日志：`results/logs/train_*.log`；
- 汇总表与图表（运行后生成）：`results/summary_all_runs.csv`、`summary_mean_std.csv`、`summary_table.md`、`ensemble_metrics.csv`、`ensemble_table.md`、`figures/`；
- README 结果表与 Loss 曲线：`.venv/Scripts/python.exe scripts/build_results.py --update_readme` 自动填入；
- Web 演示：`.venv/Scripts/python.exe -m streamlit run app.py`，会自动发现 `results/runs/` 与 `saved_models/` 中的模型。

**G. 可选：打包结果用于备份/提交**

```bash
.venv/Scripts/python.exe scripts/pack_outputs.py --runs_dir results/runs --out_zip results/outputs_backup.zip
```

默认只带已完成 run 的指标/日志/预测/曲线与 ≤90MB 的 `best_model.pt`（Bi-LSTM 等），跳过完整 checkpoint 与大型 Transformer 权重；`--max_model_mb` 或 `--include_transformer_models` 可调整。

---

## 7. 结果复核与追加实验（组员更新合并）

> 以下内容来自组员在代码托管平台的补充；原始归档记录反映当时实际运行情况，复跑时请把结果放到独立目录，避免覆盖 `results/runs/` 归档与 `results/paired/`。

### 7.1 检查计划（不训练）

```bash
.venv/Scripts/python.exe scripts/run_experiments.py --stage all --dry_run
```

该命令只列出各阶段将执行的训练命令，不会开始训练；原始 68 条归档需区分不同任务、模型与种子数。

### 7.2 优先复核小数据集（QDIFF）

```bash
.venv/Scripts/python.exe scripts/download_data.py --datasets qdiff
.venv/Scripts/python.exe scripts/prepare_data.py --datasets qdiff
.venv/Scripts/python.exe scripts/run_experiments.py --stage core --datasets qdiff --device cpu --output_root results/runs/check
.venv/Scripts/python.exe scripts/build_results.py --runs_dir results/runs/check --results_dir results/runs/check_summary
```

普通分类比较 ACC 与 Macro-F1，有序分类另看 QWK 和等级误差。使用 `scripts/paired_study.py` 可单独复核 QDIFF 的 Bi-LSTM vs Bi-LSTM+Attn 三对随机种子实验（默认写入 `results/paired/`，会覆盖现有追加归档；保留原记录请在副本运行或使用 `--collect-only` 复用已有 `results/runs/paired`）。

### 7.3 全量训练

```bash
.venv/Scripts/python.exe scripts/download_data.py --datasets dtqdc racepp qdiff
.venv/Scripts/python.exe scripts/prepare_data.py --datasets dtqdc racepp qdiff
.venv/Scripts/python.exe scripts/run_experiments.py --stage all --device auto --output_root results/runs/full
.venv/Scripts/python.exe scripts/build_results.py --runs_dir results/runs/full --results_dir results/runs/full_summary
```

预训练权重与分词器需要联网下载。重新生成的指标和图保存在 `full_summary`，历史归档图表位于 `results/figures`。训练结束后检查各运行目录的 `metrics.json`、`history.csv`、`predictions_test.csv` 与 `_SUCCESS.json`；控制台中断时先用 `scripts/train_status.py --runs_dir results/runs/full` 检查完成状况，再查看 `scripts/run_experiments.py --help` 中的续训选项。

### 7.4 报告分析与离线复算（组员新增脚本）

```bash
.venv/Scripts/python.exe scripts/analyze.py          # 重建 results/analysis 的总览/损失/误差/架构图
.venv/Scripts/python.exe scripts/report_figures.py   # 重建分布/规模对照/置信度图与 CSV
.venv/Scripts/python.exe scripts/verify_report.py    # 只读复算报告：重叠、集成、置信度、案例
```

- 同种子对比必须同时固定任务、数据划分与输入模式；新旧运行分开保存；
- 对 QDIFF，从逐题预测计算宏平均 OvR AUC，不能从 ACC 反推；
- 只对训练中未出现的题干评估时，应检查实际分母（`summary_unseen.csv`）；训练集下采样和文本规范化也会影响比较；
- 工程只跟踪合成样例；不得把下载的数据、训练缓存、云端账号或密码提交到公开仓库。

### 7.5 自定义 CSV 与前端入口

- 训练可用 `--file_path` 直接读取自定义 CSV（沿用 `data/sample.csv` 表头：`id` 唯一、`split` 覆盖 train/val/test、`label` ∈ [0,1]、`class_label` 从 0 开始；`--dataset` 选择匹配的标签配置）。
- 前端入口为 `app.py`（EduDiff 五个页面），界面组件在 `interface.py` / `interface.css`，试卷分析在 `paper.py`；Windows 可双击 `start.bat` 启动，或：
  ```bash
  .venv/Scripts/python.exe -m streamlit run app.py
  ```
