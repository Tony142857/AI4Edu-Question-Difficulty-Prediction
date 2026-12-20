# -*- coding: utf-8 -*-
"""Streamlit web app for Question Difficulty Prediction (AI for Education).

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

# Import utils first to keep matplotlib/HF caches inside the project directory.
import utils  # noqa: F401
from utils import ROOT, read_json, write_json
from data_pipeline import DATASETS, build_input_text, get_dataset_config
from inference import Predictor, list_model_cards
from models.features import FEATURE_LABELS_ZH

MODEL_ZH = {
    "mean": "均值/多数类基线",
    "tfidf_ridge": "TF-IDF + Ridge",
    "tfidf_logreg": "TF-IDF + LogisticRegression",
    "bilstm": "Bi-LSTM",
    "bilstm_attn": "Bi-LSTM + Attention",
    "ms_attn_net": "MS-AttnNet（多尺度CNN+BiLSTM+心理测量融合）",
    "ms_attn_net_nopsych": "MS-AttnNet（消融：无心理测量特征）",
    "ms_attn_net_nomtl": "MS-AttnNet（消融：无多任务排序损失）",
    "transformer": "Transformer 微调",
    "qdp_transformer": "QDP-Transformer（多层池化+心理测量融合+LLRD）",
    "qdp_transformer_nopsych": "QDP-Transformer（消融：无心理测量特征）",
    "qdp_transformer_nomtl": "QDP-Transformer（消融：无多任务排序损失）",
}
TASK_ZH = {"regression": "回归 0–1", "classification": "分类", "ordinal": "有序分类（CORAL）"}
INPUT_MODE_ZH = {
    "q": "仅题干",
    "qo": "题干 + 选项",
    "qc": "题干 + 上下文/答案",
    "qoc": "题干 + 选项 + 上下文",
}
DATASET_PLACEHOLDER = {
    "dtqdc": ("夜间在城市道路驾驶机动车时，遇前方路口有交通信号灯，应当如何做？", "减速观察并按信号灯指示通行\n加速通过路口\n鸣喇叭后继续行驶\n随意变道通过", ""),
    "racepp": ("What is the main idea of the passage?", "The author supports the plan.\nThe author opposes the plan.\nThe author is neutral.\nThe author is uncertain.", "The passage discusses a new plan and its possible effects."),
    "qdiff": ("What gas do plants absorb from the atmosphere during photosynthesis?", "", ""),
    "sample": ("水的沸点在标准大气压下是多少摄氏度？", "80\n90\n100\n110", ""),
}


# ---------------------------------------------------------------------------
# Model discovery / loading
# ---------------------------------------------------------------------------
def _discover_models() -> List[dict]:
    cards = []
    for base in [ROOT / "saved_models", ROOT / "results" / "runs"]:
        for c in list_model_cards(base):
            if not c.get("loadable_in_app", False):
                continue
            if c.get("model") not in ("bilstm", "bilstm_attn", "ms_attn_net", "transformer", "qdp_transformer"):
                continue
            cards.append(c)
    # de-duplicate by artifact path
    seen = set()
    uniq = []
    for c in cards:
        key = str(Path(c["_artifact_path"]).resolve())
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def _card_label(card: dict) -> str:
    ds = card.get("dataset", "?")
    model = MODEL_ZH.get(card.get("model", ""), card.get("model", "?"))
    task = TASK_ZH.get(card.get("task", ""), card.get("task", "?"))
    mode = card.get("input_mode", "?")
    seed = card.get("seed", "?")
    return f"[{ds}] {model} · {task} · {mode} · seed{seed}"


def _primary_metric_text(card: dict) -> str:
    m = card.get("test_metrics") or {}
    task = card.get("task")
    if not m:
        return "未记录测试指标"
    if task == "regression":
        keys = [("rmse", "RMSE"), ("mae", "MAE"), ("pearson", "Pearson"), ("spearman", "Spearman"), ("r2", "R²")]
    else:
        keys = [("accuracy", "Acc"), ("macro_f1", "Macro-F1"), ("qwk", "QWK"), ("ordinal_mae", "Ord-MAE")]
    return " · ".join(f"{name}={float(m[k]):.3f}" for k, name in keys if k in m and m[k] is not None)


@st.cache_resource(show_spinner=False)
def _load_predictor(artifact_path: str, mtime: float) -> Predictor:
    return Predictor.load(artifact_path, device="cpu")


def _get_predictor(card: dict) -> Optional[Predictor]:
    path = Path(card["_artifact_path"])
    try:
        return _load_predictor(str(path), path.stat().st_mtime)
    except Exception as e:  # pragma: no cover - depends on local files
        st.error(f"模型加载失败：{e}\n\n请确认权重文件完整，且 Transformer 模型已下载/缓存 tokenizer。")
        return None


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def _highlight_tokens(attention: List[dict]) -> str:
    if not attention:
        return ""
    max_w = max((a["weight"] for a in attention), default=1.0) or 1.0
    parts = []
    for item in attention:
        tok = item["token"]
        w = float(item["weight"])
        display = "｜" if tok == "[sep]" else tok
        alpha = 0.06 + 0.70 * (w / max_w)
        color = "white" if alpha > 0.48 else "#1a1a1a"
        parts.append(
            f'<span style="background: rgba(255,90,40,{alpha:.3f}); color:{color}; '
            f'padding: 2px 4px; margin: 1px; border-radius: 4px; display:inline-block; '
            f'font-size: 14px;" title="weight={w:.4f}">{html.escape(display)}</span>'
        )
    return "".join(parts)


def _show_prediction_result(res: dict, predictor: Predictor, card: dict) -> None:
    task = res["task"]
    names_zh = card.get("class_names_zh") or predictor.class_names_zh
    cols = st.columns(3)
    cols[0].metric("难度分（0–1）", f"{res['score']:.3f}")
    level_idx = int(res["level"])
    label_zh = names_zh[level_idx] if 0 <= level_idx < len(names_zh) else res["level_name_zh"]
    label_en = res["level_name"]
    cols[1].metric("预测等级", f"{label_zh} ({label_en})")
    if res.get("confidence") is not None:
        cols[2].metric("置信度", f"{res['confidence']:.3f}")
    else:
        cols[2].metric("任务类型", TASK_ZH.get(task, task))
    st.progress(float(min(1.0, max(0.0, res["score"]))))

    if task == "classification" and res.get("probs"):
        dfp = pd.DataFrame({"等级": names_zh[: len(res["probs"])], "概率": res["probs"]}).set_index("等级")
        st.caption("各类别预测概率")
        st.bar_chart(dfp, height=220)
    elif task == "ordinal":
        if res.get("probs"):
            dfp = pd.DataFrame({"等级": names_zh[: len(res["probs"])], "近似概率": res["probs"]}).set_index("等级")
            st.caption("CORAL 近似类别概率（由累计边界概率差分并归一化得到）")
            st.bar_chart(dfp, height=220)
        if res.get("boundary_probs"):
            bdf = pd.DataFrame(
                {
                    "边界": [f"P(等级 > {i})" for i in range(len(res["boundary_probs"]))],
                    "概率": res["boundary_probs"],
                }
            ).set_index("边界")
            with st.expander("查看有序边界概率"):
                st.dataframe(bdf, width="stretch")
    elif task == "regression":
        st.caption("回归模型直接输出 0–1 难度分；等级由训练集学到的分箱中心/阈值映射得到。")

    if res.get("attention"):
        att = res["attention"]
        attn_title = MODEL_ZH.get(predictor.model_name, predictor.model_name)
        st.subheader(f"注意力可视化（{attn_title}）")
        st.markdown(
            "<div style='line-height:2.0'>" + _highlight_tokens(att) + "</div>",
            unsafe_allow_html=True,
        )
        top = sorted(att, key=lambda x: -x["weight"])[:15]
        tdf = pd.DataFrame(
            {
                "词元": ["｜" if x["token"] == "[sep]" else x["token"] for x in top],
                "权重": [x["weight"] for x in top],
            }
        )
        st.caption("Top-15 高权重词元")
        st.bar_chart(tdf.set_index("词元"), height=240)
        st.caption("注意力权重反映模型在本次预测中更关注的词元，不等同于因果解释。")
    elif predictor.model_name == "transformer":
        st.caption("基础 Transformer 模型暂不展示 token 注意力；可选择 QDP-Transformer 或 Bi-LSTM+Attention。")

    if res.get("psych_features"):
        pf = res["psych_features"]
        with st.expander("查看题目多维语言学与心理测量复杂度特征"):
            c_cols = st.columns(4)
            c_cols[0].metric("词汇丰富度 (TTR)", f"{pf.get('q_ttr', 0.0):.3f}")
            c_cols[1].metric("字符信息熵", f"{pf.get('q_char_entropy', 0.0):.2f}")
            c_cols[2].metric("否定/陷阱线索", "有" if pf.get("q_negation_flag", 0.0) > 0 else "无")
            c_cols[3].metric("干扰项最高相似度", f"{pf.get('opt_pairwise_jaccard_max', 0.0):.3f}")
            feat_rows = [
                {"特征键": k, "特征含义": FEATURE_LABELS_ZH.get(k, k), "数值": round(float(v), 4)}
                for k, v in pf.items()
            ]
            st.dataframe(pd.DataFrame(feat_rows), width="stretch")


def _model_selector(cards: List[dict]) -> Optional[dict]:
    if not cards:
        return None
    labels = [_card_label(c) for c in cards]
    # make labels unique
    seen: Dict[str, int] = {}
    uniq_labels = []
    for lb in labels:
        if lb in seen:
            seen[lb] += 1
            uniq_labels.append(f"{lb} ({seen[lb]})")
        else:
            seen[lb] = 1
            uniq_labels.append(lb)
    choice = st.sidebar.selectbox("预测模型", uniq_labels, index=0)
    return cards[uniq_labels.index(choice)]


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_single(cards: List[dict], selected: Optional[dict]) -> None:
    st.title("🔍 单题难度预测")
    st.caption("输入题目文本（以及模型需要的选项/上下文），预测 0–1 难度分与难度等级。")
    if selected is None:
        st.info(
            "当前没有可用的神经网络模型权重。\n\n"
            "你可以：\n"
            "1. 先在本地运行 `python train.py --dataset sample --model bilstm_attn --epochs 3` 生成演示模型；或\n"
            "2. 在本地运行实验（`python scripts/run_local.py --stage core`）生成 `results/runs/`（需包含 `best_model.pt` 与 `model_card.json`）；\n"
            "3. 运行 `streamlit run app.py` 查看实验看板（无需模型权重）。"
        )
        return
    card = selected
    meta = DATASETS.get(card["dataset"], {})
    st.markdown(
        f"**当前模型**：{_card_label(card)}  \n"
        f"**数据集**：{card.get('dataset_display_name', card['dataset'])}  \n"
        f"**测试集指标**：{_primary_metric_text(card)}  \n"
        f"**输入模式**：`{card.get('input_mode')}`（{INPUT_MODE_ZH.get(card.get('input_mode'), '')}）"
    )
    predictor = _get_predictor(card)
    if predictor is None:
        return

    mode = card.get("input_mode", "q")
    placeholder_q, placeholder_o, placeholder_c = DATASET_PLACEHOLDER.get(card["dataset"], ("请输入题目文本", "", ""))
    with st.form("single_form"):
        question = st.text_area("题目文本（必填）", height=110, placeholder=placeholder_q)
        options_text = ""
        context_text = ""
        if "o" in mode:
            options_text = st.text_area(
                "选项（每行一个；可选，但训练时使用了选项，建议填写）",
                height=110,
                placeholder=placeholder_o or "选项 A\n选项 B\n选项 C\n选项 D",
            )
        if "c" in mode:
            ctx_label = "文章/段落上下文" if card["dataset"] == "racepp" else (
                "参考答案 / 辅助上下文" if card["dataset"] == "qdiff" else "上下文（可选）"
            )
            context_text = st.text_area(ctx_label, height=130, placeholder=placeholder_c)
        submitted = st.form_submit_button("预测难度", type="primary")

    if submitted:
        if not question.strip():
            st.warning("请填写题目文本。")
            return
        text = build_input_text(question, options_text, context_text, mode)
        with st.spinner("正在推理..."):
            try:
                results = predictor.predict_components([question], [options_text], [context_text])
            except Exception as e:
                st.error(f"推理失败：{e}")
                return
        res = results[0]
        _show_prediction_result(res, predictor, card)
        with st.expander("查看模型实际输入文本"):
            st.code(text, language=None)


def page_batch(cards: List[dict], selected: Optional[dict]) -> None:
    st.title("📄 批量难度预测")
    st.caption("上传 CSV（列：question，可选 options / context），批量输出难度分与等级。")
    if selected is None:
        st.info("请先准备可用的模型权重（见“单题难度预测”页说明）。")
        return
    card = selected
    predictor = _get_predictor(card)
    if predictor is None:
        return
    st.markdown(f"**当前模型**：{_card_label(card)}  \n**输入模式**：`{card.get('input_mode')}`")

    template = pd.DataFrame(
        [
            {"question": "夜间在城市道路驾驶机动车时，遇前方路口有交通信号灯，应当如何做？", "options": "减速观察并按信号灯指示通行\n加速通过路口\n鸣喇叭后继续行驶\n随意变道通过", "context": ""},
            {"question": "What is the capital of France?", "options": "London\nParis\nBerlin\nRome", "context": ""},
        ]
    )
    st.download_button(
        "下载批量预测模板 CSV",
        data=template.to_csv(index=False).encode("utf-8-sig"),
        file_name="batch_prediction_template.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("上传 CSV 文件", type=["csv"])
    if uploaded is None:
        return
    df = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            uploaded.seek(0)
            df = pd.read_csv(uploaded, encoding=enc)
            break
        except Exception:
            df = None
    if df is None or df.empty:
        st.error("CSV 读取失败或为空，请检查文件编码与内容。")
        return
    if "question" not in df.columns:
        st.error("CSV 必须包含 `question` 列。")
        return
    mode = card.get("input_mode", "q")
    if "o" in mode and "options" not in df.columns:
        st.warning("当前模型的输入模式包含选项，但 CSV 未提供 `options` 列：将仅使用题干/上下文进行预测，效果可能下降。")
    if "c" in mode and "context" not in df.columns:
        st.warning("当前模型的输入模式包含上下文，但 CSV 未提供 `context` 列：将省略上下文进行预测，效果可能下降。")
    if len(df) > 5000:
        st.warning("文件超过 5000 行，将只处理前 5000 行。")
        df = df.iloc[:5000].copy()
    st.write(f"共读取 {len(df)} 行，预览：")
    st.dataframe(df.head(5), width="stretch")

    if st.button("开始批量预测", type="primary"):
        mode = card.get("input_mode", "q")
        questions = df["question"].fillna("").astype(str).tolist()
        options = df["options"].fillna("").astype(str).tolist() if "options" in df.columns else [""] * len(df)
        contexts = df["context"].fillna("").astype(str).tolist() if "context" in df.columns else [""] * len(df)
        texts = [build_input_text(q, o, c, mode) for q, o, c in zip(questions, options, contexts)]
        with st.spinner(f"正在批量推理 {len(texts)} 条..."):
            try:
                preds = predictor.predict_components(questions, options, contexts, batch_size=32)
            except Exception as e:
                st.error(f"批量推理失败：{e}")
                return
        names_zh = card.get("class_names_zh") or predictor.class_names_zh
        out = df.copy()
        out["difficulty_score"] = [round(p["score"], 6) for p in preds]
        out["level"] = [p["level_name"] for p in preds]
        out["level_zh"] = [
            names_zh[p["level"]] if 0 <= p["level"] < len(names_zh) else p["level_name_zh"] for p in preds
        ]
        out["confidence"] = [None if p.get("confidence") is None else round(p["confidence"], 6) for p in preds]
        if preds and preds[0].get("probs"):
            k = len(preds[0]["probs"])
            for j in range(k):
                nm = names_zh[j] if j < len(names_zh) else str(j)
                out[f"prob_{nm}"] = [round(p["probs"][j], 6) if p.get("probs") else None for p in preds]
        st.success(f"完成 {len(preds)} 条预测。")
        st.dataframe(out, width="stretch")
        counts = pd.Series([p["level_name_zh"] for p in preds]).value_counts()
        st.caption("预测等级分布")
        st.bar_chart(counts, height=220)
        st.download_button(
            "下载预测结果 CSV",
            data=out.to_csv(index=False).encode("utf-8-sig"),
            file_name="batch_prediction_results.csv",
            mime="text/csv",
        )


def _collect_run_metrics(base_dirs: Optional[List[Path]] = None) -> pd.DataFrame:
    rows = []
    for runs_dir in (base_dirs or [ROOT / "results" / "runs"]):
        if not runs_dir.exists():
            continue
        for p in sorted(runs_dir.rglob("metrics.json")):
            try:
                m = read_json(p)
            except Exception:
                continue
            row = {
                "run": p.parent.name,
                "dataset": m.get("dataset"),
                "task": m.get("task"),
                "model": m.get("model"),
                "input_mode": m.get("input_mode"),
                "seed": m.get("seed"),
                "best_epoch": m.get("best_epoch"),
            }
            row.update(m.get("test_metrics") or {})
            row["_dir"] = str(p.parent)
            rows.append(row)
    return pd.DataFrame(rows)


def page_dashboard() -> None:
    st.title("📊 实验看板")
    st.caption("汇总 `results/runs/` 中的实验结果、Seed 集成与 Loss 曲线。")
    summary_csv = ROOT / "results" / "summary_mean_std.csv"
    runs_df = _collect_run_metrics([ROOT / "results" / "runs"])
    local_df = _collect_run_metrics([ROOT / "saved_models"])
    if summary_csv.exists():
        try:
            summ = pd.read_csv(summary_csv)
            st.subheader("模型对比汇总（mean ± std）")
            datasets = ["全部"] + sorted(summ["dataset"].dropna().unique().tolist())
            ds_choice = st.selectbox("数据集筛选", datasets, index=0)
            show = summ if ds_choice == "全部" else summ[summ["dataset"] == ds_choice]
            # Build a display-friendly table
            display_rows = []
            for _, r in show.iterrows():
                task = r["task"]
                base = {
                    "数据集": r["dataset"],
                    "任务": TASK_ZH.get(task, task),
                    "模型": MODEL_ZH.get(r["model"], r["model"]),
                    "输入": r["input_mode"],
                    "Seeds": int(r["n_seeds"]) if pd.notna(r.get("n_seeds")) else 0,
                }
                metric_cols = (
                    [("rmse", "RMSE"), ("mae", "MAE"), ("pearson", "Pearson"), ("spearman", "Spearman"), ("r2", "R²"), ("level_macro_f1", "Level-MacroF1")]
                    if task == "regression"
                    else [("accuracy", "Acc"), ("macro_f1", "Macro-F1"), ("qwk", "QWK"), ("ordinal_mae", "Ord-MAE"), ("score_mae", "Score-MAE")]
                )
                for key, label in metric_cols:
                    mk, sk = f"{key}_mean", f"{key}_std"
                    if mk in r and pd.notna(r.get(mk)):
                        std_v = r.get(sk)
                        base[label] = f"{float(r[mk]):.4f}" + (f" ± {float(std_v):.4f}" if pd.notna(std_v) and float(std_v) > 1e-12 else "")
                display_rows.append(base)
            st.dataframe(pd.DataFrame(display_rows), width="stretch")
            ens_csv = ROOT / "results" / "ensemble_metrics.csv"
            if ens_csv.exists():
                with st.expander("查看同模型 Seed 集成结果"):
                    ens = pd.read_csv(ens_csv)
                    st.dataframe(ens, width="stretch")
            cross_csv = ROOT / "results" / "cross_ensemble_metrics.csv"
            if cross_csv.exists():
                with st.expander("查看跨架构 Stacking 集成结果（验证集寻优 + 测试集评估）"):
                    cross = pd.read_csv(cross_csv)
                    st.dataframe(cross, width="stretch")
            unseen_csv = ROOT / "results" / "summary_unseen.csv"
            if unseen_csv.exists():
                with st.expander("查看严格未见过样本（Unseen Test）泛化指标"):
                    unseen_df = pd.read_csv(unseen_csv)
                    st.dataframe(unseen_df, width="stretch")
        except Exception as e:
            st.warning(f"读取汇总表失败：{e}")
    elif not runs_df.empty:
        st.subheader("单次运行指标")
        st.dataframe(runs_df.drop(columns=["_dir"]), width="stretch")
    elif not local_df.empty:
        st.subheader("本地演示模型指标（saved_models/，单 seed）")
        st.dataframe(local_df.drop(columns=["_dir"]), width="stretch")
        st.info(
            "正式多 seed / 全量实验推荐使用 Google Colab GPU 训练（详见 `docs/COLAB_TRAIN_GUIDE.md`），"
            "下载训练产物后运行 `python scripts/build_results.py --update_readme` 自动更新看板与 README。"
        )
    else:
        st.info(
            "暂无实验结果。请参考 `docs/COLAB_TRAIN_GUIDE.md` 在 Colab 训练后导入结果，"
            "或在本地运行 `python scripts/run_local.py --stage all --finalize`。"
        )

    st.subheader("Loss 曲线")
    figures = []
    fig_dir = ROOT / "results" / "figures"
    if fig_dir.exists():
        figures = sorted(fig_dir.glob("*.png"))
    if not figures:
        for df_src in (runs_df, local_df):
            if df_src is not None and not df_src.empty:
                figures = sorted(Path(p) for p in df_src["_dir"].map(lambda d: Path(d) / "loss_curve.png") if Path(p).exists())
                if figures:
                    break
    if figures:
        names = [f.name for f in figures]
        choice = st.selectbox("选择运行", names, index=0)
        st.image(str(figures[names.index(choice)]), caption=choice, width="stretch")
    else:
        st.caption("暂无 Loss 曲线（运行实验后自动生成）。")

    st.subheader("数据集概览")
    ds_rows = []
    for name in ["dtqdc", "racepp", "qdiff", "sample"]:
        meta_path = ROOT / "data" / "processed" / name / "meta.json"
        if meta_path.exists():
            try:
                m = read_json(meta_path)
                stt = m.get("split_stats", {})
                ds_rows.append(
                    {
                        "数据集": name,
                        "展示名": m.get("display_name"),
                        "train/val/test": "/".join(str(stt.get(s, {}).get("rows", 0)) for s in ["train", "val", "test"]),
                        "默认任务": m.get("task"),
                        "类别数": m.get("num_classes"),
                        "默认输入": m.get("default_input_mode"),
                    }
                )
            except Exception:
                pass
    if ds_rows:
        st.dataframe(pd.DataFrame(ds_rows), width="stretch")


def page_info() -> None:
    st.title("📚 模型与数据集说明")
    st.markdown(
        """
### 任务定义
**题目难度预测（Question Difficulty Prediction / QDE）**：输入题目文本（可附带选项/上下文），
预测 0–1 难度分数或有序难度等级。难度标签来自真实作答统计或专家/来源分级。

### 模型
- **Mean / Majority**：均值回归 / 多数类分类下界基线。
- **TF-IDF + Ridge / LogisticRegression**：传统机器学习基线（对应参考仓库 TMLA 思路）。
- **Bi-LSTM / Bi-LSTM + Attention**：核心复现模型。Bi-LSTM 编码题干+选项+上下文，
  masked additive attention 聚合词元表示，再与平均/最大池化拼接后经 MLP 输出。
- **MS-AttnNet（创新轻量网络）**：多尺度 1D-CNN（2/3/5-gram）与 Packed Bi-LSTM 门控融合 + 4 头注意力池化
  + 26 维教育心理测量/语言学特征门控融合 + Multi-Sample Dropout。
- **CORAL / OrderedLogit 有序分类（改进）**：`OrderedLogitHead` 参数化严格递增阈值并结合 Balanced DRPS 损失，
  保证累积边界概率单调一致并缓解稀有难度档位不均衡。
- **Transformer / QDP-Transformer（旗舰创新）**：在标准 BERT/DistilBERT 微调基础上，引入
  `hfl/chinese-roberta-wwm-ext`（中文）与 `roberta-base`（英文，亦可经 `--encoder_name` 切换 `microsoft/deberta-v3-base`）、加权多层池化、
  token 注意力池化、心理测量特征门控融合、多任务排序+辅助有序损失以及分层学习率衰减（LLRD）。
- **Seed 集成 & 跨架构 Stacking**：同配置多种子预测平均；以及基于验证集最优非负权重的多模型家族协同融合。

### 评价指标
- 回归（0–1）：RMSE、MAE、Pearson、Spearman、R²；并可将预测映射到等级报告 Level-Acc/Macro-F1/QWK。
- 分类 / 有序分类：Accuracy、Macro-F1、Weighted-F1、QWK、Balanced Accuracy、Ordinal MAE；并报告 Score-MAE/RMSE。

### 数据与许可
"""
    )
    for name in ["dtqdc", "racepp", "qdiff"]:
        cfg = get_dataset_config(name)
        st.markdown(f"#### {cfg['display_name']} (`{name}`)")
        st.write(cfg["description"])
        st.write(f"**语言**：{cfg['language']} ｜ **默认任务**：{TASK_ZH.get(cfg['task'], cfg['task'])} ｜ **等级**：{', '.join(cfg['class_names'])}")
        st.write(f"**许可**：{cfg['license']}")
        if cfg.get("homepage"):
            st.write(f"**主页**：{cfg['homepage']}")
        if cfg.get("paper"):
            st.write(f"**论文**：{cfg['paper']}")
        if cfg.get("citation"):
            st.caption("引用：" + cfg["citation"])
    st.caption("说明：仓库不包含真实数据集的原始数据，仅包含由 `scripts/download_data.py` 下载并转换的脚本；`data/sample.csv` 为合成样例。")
    st.markdown(
        """
### 局限性与注意事项
- 注意力权重只表示模型关注度，不等同于因果解释。
- 题目难度受考生群体、考试环境等影响，模型预测仅供参考，不能替代专家审题与实测校准。
- 不同数据集标签口径不同（作答错误率 / 学段 / 专家标注），跨数据集数值不可直接横向比较。
- 受限于课程项目算力与时间，超参数未做大规模搜索；可通过 `scripts/run_experiments.py` 复现完整流程。
"""
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="AI 赋能智慧教育 · 题目难度预测", page_icon="📚", layout="wide")
    st.sidebar.title("📚 题目难度预测")
    st.sidebar.caption("Question Difficulty Prediction · PyTorch")
    nav = st.sidebar.radio("导航", ["单题预测", "批量预测", "实验看板", "模型与数据"], index=0)
    cards = _discover_models()
    selected = _model_selector(cards) if nav in ("单题预测", "批量预测") else None
    if selected is not None:
        st.sidebar.markdown("---")
        st.sidebar.caption(f"数据集：{selected.get('dataset_display_name', selected['dataset'])}")
        st.sidebar.caption(f"指标：{_primary_metric_text(selected)}")
        st.sidebar.caption("推理设备：CPU")
    elif nav in ("单题预测", "批量预测"):
        st.sidebar.warning("暂无可用模型权重")
    st.sidebar.markdown("---")
    st.sidebar.caption("所有数据/权重/缓存均保存在项目目录内。")

    if nav == "单题预测":
        page_single(cards, selected)
    elif nav == "批量预测":
        page_batch(cards, selected)
    elif nav == "实验看板":
        page_dashboard()
    else:
        page_info()


if __name__ == "__main__":
    main()
