# Google Colab + Google Drive 训练与断点续训操作手册

> 适用项目：`AI 赋能智慧教育 · 题目难度预测 (Question Difficulty Prediction)`  
> Google Drive 项目目录：`MyDrive/QDP_AI_For_Edu`  
> Colab 入口 Notebook：`MyDrive/QDP_AI_For_Edu/colab/QDP_Colab_Training.ipynb`

---

## 1. Google Drive 目录结构说明

本项目已在你的 Google Drive 根目录建立 **`QDP_AI_For_Edu/`**，结构如下：

```text
MyDrive/QDP_AI_For_Edu/
├── qdp_code_bundle.zip              # 轻量干净源码压缩包（供 Colab 秒级解压到本地高速盘）
├── COLAB_TRAIN_GUIDE.md             # 本操作手册副本
├── colab/
│   └── QDP_Colab_Training.ipynb     # 一键运行 Notebook（右键 -> 打开方式 -> Google Colaboratory）
├── data/
│   └── processed/                   # 首次运行自动下载并缓存预处理后的 dtqdc / racepp / qdiff
├── cache/
│   └── huggingface/                 # （已停用 Drive FUSE 缓存；HF 模型改存 Colab 本地 SSD /content/.hf_cache）
└── outputs/
    ├── runs/                        # 每个实验 run 的断点、最优权重、指标、预测 CSV、_SUCCESS.json
    ├── logs/                        # 实时训练日志文件（colab_YYYYmmdd_HHMMSS.log）
    └── results/                     # 汇总表、Stacking 集成结果、Loss 曲线、qdp_colab_outputs.zip
```

> **重要设计**：训练时代码和数据集在 Colab 本地高速盘 `/content/qdp_project` 运行，避免 Drive FUSE 小文件 I/O 拖慢训练；同时每个 epoch 结束、以及每 **10 分钟**（epoch 内断点）都会通过临时文件 + `os.replace` 原子同步到 `MyDrive/QDP_AI_For_Edu/outputs/runs/`。

---

## 2. 上手步骤（只需 3 步）

### 第 1 步：打开 Notebook 并开启 GPU
1. 在浏览器打开 Google Drive，进入 `MyDrive/QDP_AI_For_Edu/colab/`。
2. 双击或右键 **`QDP_Colab_Training.ipynb`** → **打开方式** → **Google Colaboratory**。
3. 点击顶部菜单：**代码执行程序 (Runtime) → 更改运行时类型 (Change runtime type)** → 硬件加速器选择 **GPU**（推荐 **T4** 免费版，或 **L4 / A100** 高级版）。

### 第 2 步：运行初始化单元格（Cell 1–4）
按顺序运行前 4 个单元格：
- **Cell 1**：挂载 Google Drive，创建 `QDP_AI_For_Edu` 输出/缓存目录，检查 GPU 型号、显存及 BF16 支持。
- **Cell 2**：将 `qdp_code_bundle.zip` 解压到 `/content/qdp_project`，安装 `requirements-colab.txt`（故意跳过 `torch`，保留 Colab 原生 CUDA PyTorch，避免版本冲突）。
- **Cell 3**：同步或自动下载 `dtqdc`、`racepp`、`qdiff` 三个数据集并缓存到 Drive `data/processed/`，同时生成 `eda_report.md`。
- **Cell 4**：执行 15 秒 GPU 冒烟测试（`sample` + `ms_attn_net`）并运行核心单元测试，验证心理测量特征融合与 Drive 同步链路正常。

### 第 3 步：分阶段运行实验（Cell 6–10）与汇总（Cell 11）
建议按顺序分阶段运行（每个阶段均可随时中断，重跑同一 Cell 即自动续训）：

| Cell | 阶段名 (`--stage`) | 包含内容 | Run 数 | T4 预估耗时 | L4/A100 预估耗时 |
|---|---|---|---:|---:|---:|
| **Cell 6** | `core` | Mean / TF-IDF 基线 + Bi-LSTM + Bi-LSTM+Attention（3 seeds） | 18 | 约 12–18 min | 约 5–10 min |
| **Cell 7** | `improved` + `innovative_rnn` | CORAL 有序分类 + **MS-AttnNet**（多尺度 CNN+BiLSTM+4头注意力+心理测量融合+OrderedLogit/Multi-Task） | 22 | 约 25–35 min | 约 12–18 min |
| **Cell 8** | `ablation` | 输入模式消融（`q/qo/qc/qoc`）+ 心理测量/多任务创新消融 | 7 | 约 8–12 min | 约 4–6 min |
| **Cell 9** | `transformer` | 经典 `bert-base-chinese`（DT-QDC）+ `distilbert-base-uncased`（RACE++/QDIFF） | 9 | 约 35–55 min | 约 12–20 min |
| **Cell 10** | `innovative_transformer` | 旗舰 **QDP-Transformer**（`hfl/chinese-roberta-wwm-ext` + `roberta-base`，BF16/SDPA+多层池化+心理测量+LLRD） | 12 | 约 60–90 min（可分数据集跑） | 约 45–60 min（RACE++ 单次约 10–14 min） |
| **Cell 11** | 汇总打包 | 生成全部对比表、严格 Unseen 指标、**跨架构 Stacking 集成**并打包 `qdp_colab_outputs.zip` | - | 约 1 min | 约 1 min |

> 提示：若在免费版 T4 上运行 **Cell 10 (`innovative_transformer`)**，可在单元格下拉框 `DATASETS_TO_RUN` 先选 `qdiff`（最快），再选 `dtqdc`，最后选 `racepp`；即便中途断线也无需担心，原因见第 3 节。

---

## 3. 断点继续训练机制（Colab 断线/超时全自动恢复）

本项目针对 Colab 常见的浏览器断连、免费版限时断线、抢占回收做了**三层原子保护**：

1. **已完成标记（`_SUCCESS.json`）**：
   - 每个 run 只有写完 `config.json`、`metrics.json`、`predictions_val.csv`、`predictions_test.csv`、`model_card.json`、`best_model.pt` 后，才会**最后原子写入** `_SUCCESS.json` 并同步到 Drive。
   - 下次运行同阶段或 `all` 时，只要本地或 Drive 上存在完整 `_SUCCESS.json`，该 run 会直接显示 `SKIP (completed: backup)` 跳过，绝不重复训练。
2. **Epoch 级 + Epoch 内精确断点（`checkpoint.pt`）**：
   - 每个 epoch 结束时，原子保存完整训练状态：`model_state`、`optimizer_state`、`scheduler_state`、`scaler_state`、`feature_scaler`、`best_metric`、`best_epoch`、`best_val_metrics`、`patience_counter`、`history` 以及 Python/NumPy/PyTorch/CUDA 随机数状态。
   - **针对耗时较长的 Transformer / RACE++ run**：训练过程中每 **10 分钟**（可通过 `--save_every_minutes` 调整，Notebook 中已设为 8 分钟）以及收到 `SIGTERM` 抢占信号时，会在优化器更新边界原子保存 **epoch 内断点**（记录确定性样本排列 `epoch_order` 与已训练样本数 `epoch_samples_seen`），并同步至 Drive。
   - 断线重连后，重新运行 **Cell 1 → Cell 2 → 刚才中断的阶段 Cell**，`train.py` 会自动从 Drive 拉取最新的 `checkpoint.pt`：
     - 若处于 epoch 内中断：跳过该 epoch 已训练过的样本，从 `epoch_order[epoch_samples_seen:]` 精确接续跑完本 epoch；
     - 若已完成早停但未写完评估：直接加载 `best_model.pt` 补做验证/测试评估，不多训多余 epoch；
     - 若修改了 `batch_size` 等核心超参：自动检测配置不一致并干净重启该 run（其余已完成 run 依然跳过）。
3. **自动磁盘清理**：
   - `transformer` 与 `qdp_transformer` 的完整 `checkpoint.pt`（含 AdamW 优化器状态，约 1 GB/个）仅在**训练中途**保留用于续训；一旦该 run 完全成功并写出 `_SUCCESS.json`，会自动清理本地及 Drive 上的 `checkpoint.pt`，只保留 `best_model.pt` 与结果文件，防止占满 Drive 空间（如需保留可加 `--keep_final_checkpoint`）。

### 查看训练进度
随时运行 **Cell 5**（或命令行）：
```bash
python scripts/train_status.py --runs_dir /content/drive/MyDrive/QDP_AI_For_Edu/outputs/runs --verbose
```
可实时查看 6 个阶段各自的 `completed / in_progress / pending` 数量以及当前正在训练 run 的最后 epoch 指标。

---

## 4. 关键算法与显存自适应说明

- **L4 / A100 满载加速引擎与骨架切换**：
  - 英文旗舰骨架默认从 `microsoft/deberta-v3-base` 切换为 **`roberta-base`**（与中文 `hfl/chinese-roberta-wwm-ext` 对称），可直接走原生 **BF16 + PyTorch SDPA（FlashAttention）**，在 L4 上较 DeBERTa-v3 FP32 提速约 **4–5 倍**；如此前已用 `deberta-v3-base` 跑完同名 run，`run_experiments.py` 会自动检测 `config.json` 中的 `encoder_name` 变更并干净重跑覆盖；
  - **显存自适应 Batch Size & 学习率缩放**：L4/A100（显存 `>=20 GB`）下 `QDP-Transformer`（非 DeBERTa）自动使用 `batch_size=32, grad_accum=1, lr=3e-5`（T4 上 `racepp` 自动回退 `16x2` 保持等效 batch 32）；
  - **CUDA `AdamW(fused=True)` + Linux `num_workers=2` + 验证/测试 2× Batch Size**：减少 Python/核函数调度开销，充分压榨 GPU；
  - **长度分桶 Megabatch + 动态 Padding**：按相似长度分批并对齐到 8 的倍数，大幅降低自注意力无效填充计算；
  - **保留 DeBERTa-v3 安全兼容**：如需手动对比 `--encoder_name microsoft/deberta-v3-base`，在 `--amp_dtype auto` 下仍自动启用 `FP32 + TF32` 防 NaN。
- **若仍遇到显存不足（CUDA OOM）**：在命令行中传入更小的 `--batch_size`（例如 `--batch_size 4`）：
  ```bash
  !python scripts/run_colab.py --drive_root /content/drive/MyDrive/QDP_AI_For_Edu \
    --stage innovative_transformer --datasets racepp --batch_size 4
  ```
- **Hugging Face 缓存位于 Colab 本地高速盘（`/content/.hf_cache`）**：Google Drive FUSE 文件系统不支持 POSIX 符号链接与 `safetensors` 的 `mmap()`，直接放 Drive 会导致 `SafetensorError: header too large`。`run_colab.py` 已将 `HF_HOME` 固定在 Colab 本地盘 `/content/.hf_cache`，并在 `models/transformer_model.py` 中加入了坏缓存自动 `force_download=True` 兜底重试。
- **DeBERTa-v3 的 Protobuf 版本要求**：`requirements-colab.txt` 已固定 `protobuf>=7.36.1` 以兼容 Colab 安装的 `transformers` 5.x（`sentencepiece_model.proto` gencode 7.36.1）。每当更新了 `qdp_code_bundle.zip` 后，请重新运行 **Cell 2** 以同步最新代码与依赖；`get_tokenizer()` 遇到 Protobuf 版本不匹配时会直接给出明确升级提示，而不再反复触发 `force_download=True`。
- **超参升级后重跑已完成子集（可选）**：已完成的 run 默认自动跳过；如希望用校准后的 `QDP-Transformer` 默认参数刷新已完成的数据集（例如 DT-QDC 的 5 个 run），可运行：
  ```bash
  !python scripts/run_colab.py --drive_root /content/drive/MyDrive/QDP_AI_For_Edu \
    --stage innovative_transformer --datasets dtqdc --force --save_every_minutes 8 --no-finalize
  ```

---

## 5. 将 Colab 训练结果同步回本地项目并展示 Web 系统

在 Colab 运行完 **Cell 11** 后，`MyDrive/QDP_AI_For_Edu/outputs/results/` 中会生成：
- `summary_all_runs.csv`、`summary_mean_std.csv`、`summary_table.md`
- `summary_unseen.csv`（严格剔除测试集中与训练集题干重复样本后的真实泛化指标）
- `ensemble_metrics.csv`（同模型多种子集成）
- `cross_ensemble_metrics.csv`（验证集寻优的跨架构 Stacking 集成）
- `figures/*.png`（各 run Loss 曲线）
- `qdp_colab_outputs.zip`（全部已完成 run 的轻量指标/预测/非大型权重 + 汇总表压缩包）
- 汇总与打包已启用**分步实时进度输出**、预测 CSV 内存缓存与消融变体自动拆行（`ms_attn_net_nopsych` / `ms_attn_net_nomtl` 不再混入主模型均值与跨架构 Stacking）；`pack_outputs.py` 会先在 Colab 本地高速盘 `/tmp` 暂存打包，再一次性原子拷贝到 Drive 并自动清理残留 `.tmp`。

**回到本地 Windows 项目目录（`D:/desktop/item`）后**：
1. 从 Google Drive 下载 `qdp_colab_outputs.zip` 到项目根目录（或放到 `results/qdp_colab_outputs.zip`），解压覆盖到 `D:/desktop/item/`（压缩包内部路径已按 `results/...` 组织好）。
2. （可选）如果需要把大型 `qdp_transformer` / `transformer` 的 `best_model.pt` 也拉回本地用于 Web 单题注意力演示，可单独下载对应 run 目录到 `results/runs/`（`MS-AttnNet` 与 `Bi-LSTM+Attention` 权重较小，默认已打入 `qdp_colab_outputs.zip`）。
3. 在本地使用项目虚拟环境更新 `README.md` 与启动 Streamlit：
   ```powershell
   .venv\Scripts\python.exe scripts\build_results.py --update_readme
   .venv\Scripts\python.exe -m streamlit run app.py
   ```
   即可在浏览器交互体验最新训练好的创新模型、词元注意力热力图、26 维心理测量指标卡片与多模型对比实验看板！
