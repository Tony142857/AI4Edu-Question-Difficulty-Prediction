"""在已安装项目依赖的环境中运行 python verify_report.py [EduDiff项目目录]。
直接读取仓库内的预测与权重，不下载数据。支持从项目根目录、scripts 目录或项目的上一级运行。
"""

import sys
import re
from pathlib import Path
import numpy as np
import pandas as pd


def run(base: Path):
    """Recompute the report diagnostics from local records and CPU checkpoints."""
    sys.path.insert(0, str(base))
    from inference import Predictor

    def load(folder):
        path = base / "saved_models" / folder / "predictions_test.csv"
        return pd.read_csv(path).set_index("id", verify_integrity=True)

    dt = "dtqdc/bilstm_attn_regression_qo_seed42"
    d = load(dt)
    models = [
        "bilstm_attn_classification_q_seed42",
        "bilstm_attn_ordinal_q_seed42",
        "ms_attn_net_ordinal_q_seed42",
    ]
    q = load("qdiff/" + models[0])
    y = q.y_true_class
    z = q.y_pred_class
    scores = d.y_pred_score
    loss = (scores - d.y_true_label) ** 2
    results = base / "results"

    print("2.5  数据集 / 总量 / 完整输入重叠 / 题干重叠 / 未见题干")
    eda = (results / "eda_report.md").read_text(encoding="utf-8-sig")
    unseen = pd.read_csv(results / "summary_unseen.csv")
    for dataset in ["dtqdc", "racepp", "qdiff"]:
        block = eda.split("(`" + dataset + "`)")[1].split("## ")[0]
        full, n = map(
            int,
            re.search(r"test 中与 train 完全相同的输入 (\d+)/(\d+)", block).groups(),
        )
        (count,) = unseen.loc[unseen.dataset == dataset, "unseen_test_count"].unique()
        print(dataset, n, full, n - count, count)

    print("6.5  训练指标均值与集成指标")
    m = pd.read_csv(results / "summary_mean_std.csv")
    e = pd.read_csv(results / "ensemble_metrics.csv")
    e.model = e.model.str.split("+", regex=False).str[0]
    paired = e.merge(
        m, on=["dataset", "task", "model", "input_mode", "seeds"], validate="one_to_one"
    )
    print(
        paired.loc[
            paired.task != "ordinal",
            [
                "dataset",
                "model",
                "seeds",
                "rmse_mean",
                "rmse",
                "accuracy_mean",
                "accuracy",
            ],
        ].to_string(index=False)
    )

    print("8.6  三个种子分别判对 0 至 3 次的题量")
    for model in ["bilstm", "bilstm_attn"]:
        hits = pd.Series(0, index=y.index)
        for seed in [42, 43, 44]:
            run = (
                pd.read_csv(results / "paired" / f"{model}_{seed}_predictions_test.csv")
                .set_index("id", verify_integrity=True)
                .loc[y.index]
            )
            if not run.y_true_class.equals(y):
                raise ValueError("Test labels do not match")
            hits += run.y_pred_class.eq(y).astype(int)
        print(model, pd.crosstab(y, hits, margins=True), sep="\n")

    print("9.5  各级误差")
    a = d[["y_true_label", "y_pred_score"]].groupby(d.y_true_class).mean()
    a["n"] = d.y_true_class.value_counts()
    a["mae"] = np.sqrt(loss).groupby(d.y_true_class).mean()
    a["squared_error_share"] = loss.groupby(d.y_true_class).sum() / loss.sum()
    print(a.to_string())
    print("9.6  复核量 / 找到的四五级题 / 找到的五级题")
    for k in [75, 150, 299, 449, 748]:
        levels = d.loc[scores.nlargest(k).index, "y_true_class"]
        print(k, levels.ge(3).sum(), levels.eq(4).sum())

    print("9.7  模型 / 总判对 / 报为困难 / 困难命中 / 漏检 / 误报")
    for model in models:
        run = load("qdiff/" + model).loc[y.index]
        if not run.y_true_class.equals(y):
            raise ValueError("Test labels do not match")
        pred = run.y_pred_class
        tp = (pred.eq(2) & y.eq(2)).sum()
        print(
            model,
            pred.eq(y).sum(),
            pred.eq(2).sum(),
            tp,
            y.eq(2).sum() - tp,
            pred.eq(2).sum() - tp,
        )

    print("9.8  复核量 / 规则 / 发现错误 / 发现跨两级错误")
    probs = np.sort(q[["prob_0", "prob_1", "prob_2"]].values, axis=1)
    for k in [34, 68, 103, 171]:
        for label, v in [
            ("最高概率", probs[:, 2]),
            ("概率差", probs[:, 2] - probs[:, 1]),
        ]:
            delta = (y - z).abs().iloc[np.argsort(v, kind="stable")[:k]]
            print(k, label, delta.gt(0).sum(), delta.eq(2).sum())
    print("9.9  案例")
    print(q.loc[[f"qdiff_test_{i}" for i in [0, 104, 233, 186]]].to_string())
    print("11.3 和 11.4  自编题及单题与批量结果")
    model = Predictor.load(base / "saved_models" / dt / "best_model.pt")
    a = "雨天路面湿滑，驾驶机动车应如何控制车速？"
    b = "驾驶机动车在湿滑的雨天路面上行驶，应如何控制车速？"
    c = "驾驶机动车接近学校门口时，应如何行驶？"
    o = "降低车速 || 加速通过 || 紧急制动 || 频繁变道"
    s = "减速慢行 || 加速通过 || 连续鸣喇叭 || 随意变道"
    rev = lambda t: " || ".join(t.split(" || ")[::-1])
    qs = [a, b, a, a, c, c, c]
    opts = [o, o, rev(o), "", s, rev(s), ""]
    rows = model.predict_components(qs, opts)
    solo = [
        model.predict_components([q], [opt])[0]["score"] for q, opt in zip(qs, opts)
    ]
    for i, r in enumerate(rows):
        print(i + 1, qs[i], opts[i], r["score"], r["level_name"])
    print(
        "max abs difference",
        np.max(np.abs(np.array(solo) - [r["score"] for r in rows])),
    )

    if not np.allclose(solo, [r["score"] for r in rows], rtol=0, atol=1e-6):
        raise ValueError("Single and batch scores differ by more than 1e-6")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    candidates = (
        [Path(sys.argv[1]).resolve()]
        if len(sys.argv) > 1
        else [
            here.parent if here.name == "scripts" else here,
            here / "EduDiff",
            Path.cwd(),
        ]
    )
    base = next(
        (
            p
            for p in candidates
            if (p / "inference.py").is_file() and (p / "results/paired").is_dir()
        ),
        None,
    )
    if base is None:
        raise SystemExit("Pass the EduDiff directory as the first argument.")
    run(base)
