# -*- coding: utf-8 -*-
"""Fast unit/smoke tests for the QDP project (run with pytest)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train  # noqa: E402
from data_pipeline import build_input_text, parse_options, prepare_dataset  # noqa: E402
from data_pipeline.preprocess import load_dataset_bundle  # noqa: E402
from inference import Predictor  # noqa: E402
from models import coral_probs_np  # noqa: E402
from utils import (  # noqa: E402
    compute_classification_metrics,
    compute_regression_metrics,
    encode_text,
    build_vocab,
    is_run_complete,
    map_scores_to_levels,
    tfidf_analyzer,
    tokenize_text,
)


# ---------------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------------
def test_tokenize_mixed_language_and_sep():
    tokens = tokenize_text("React 19 的新特性 [SEP] 温度是多少？ don't stop")
    assert "[sep]" in tokens
    assert "react" in tokens and "19" in tokens
    assert "温" in tokens and "度" in tokens
    assert "don't" in tokens


def test_build_input_text_modes():
    q, o, c = "Question?", ["A", "B"], "Passage text."
    assert build_input_text(q, o, c, "q") == "Question?"
    assert build_input_text(q, o, c, "qo") == "Question? [SEP] A [SEP] B"
    assert build_input_text(q, o, c, "qc") == "Question? [SEP] Passage text."
    assert build_input_text(q, o, c, "qoc") == "Question? [SEP] A [SEP] B [SEP] Passage text."
    assert build_input_text(q, "", "", "qoc") == "Question?"
    assert parse_options("A\nB\nC") == ["A", "B", "C"]
    assert parse_options("A || B") == ["A", "B"]
    with pytest.raises(ValueError):
        build_input_text(q, o, c, "qx")


def test_vocab_and_encoding():
    vocab = build_vocab(["hello world", "hello [SEP] world"], max_size=100, min_freq=1)
    assert vocab["<pad>"] == 0 and vocab["<unk>"] == 1 and vocab["[sep]"] == 2
    ids = encode_text("hello unknown", vocab, max_len=4)
    assert len(ids) <= 4
    assert len(encode_text("", vocab)) == 1
    feats = tfidf_analyzer("hello world 你好")
    assert "hello" in feats and "hello world" in feats and "world 你" in feats


def test_metrics_and_level_mapping():
    rm = compute_regression_metrics([0.2, 0.4, 0.6], [0.21, 0.39, 0.61])
    assert rm["mae"] < 0.02 and rm["rmse"] < 0.02
    assert rm["pearson"] > 0.99 and rm["r2"] > 0.99
    cm = compute_classification_metrics([0, 1, 2, 2], [0, 1, 2, 1], num_classes=3)
    assert cm["accuracy"] == 0.75
    assert "macro_f1" in cm and "qwk" in cm
    levels = map_scores_to_levels([0.1, 0.3, 0.6, 0.9], [0.25, 0.75])
    assert levels.tolist() == [0, 1, 1, 2]


def test_bilstm_attn_fp16_no_overflow():
    """Attention masking/softmax must stay in float32 under fp16 autocast (GPU fp16 regression test)."""
    from models import build_model

    torch.manual_seed(0)
    model = build_model(
        "bilstm_attn", vocab_size=40, embed_dim=16, hidden_dim=16, num_layers=2,
        dropout=0.0, num_classes=1, task="regression", pad_id=0, use_attention=True,
    ).eval()
    ids = torch.randint(1, 40, (3, 7), dtype=torch.long)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[0, 4:] = False
    mask[1, 6:] = False
    ids = ids.masked_fill(~mask, 0)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        out = model(ids, attention_mask=mask)
        w = model.last_attn_weights
    assert torch.isfinite(out).all()
    assert w is not None and w.dtype == torch.float32 and torch.isfinite(w).all()
    assert torch.allclose(w.sum(dim=1), torch.ones(w.shape[0]), atol=1e-5)
    # Pure fp16 forward (closest CPU approximation to CUDA AMP fp16 attention path)
    model_half = build_model(
        "bilstm_attn", vocab_size=40, embed_dim=16, hidden_dim=16, num_layers=2,
        dropout=0.0, num_classes=1, task="regression", pad_id=0, use_attention=True,
    ).half().eval()
    with torch.no_grad():
        out_h = model_half(ids, attention_mask=mask)
    assert torch.isfinite(out_h).all()


def test_bilstm_padding_invariance():
    """Packed Bi-LSTM outputs must not depend on right-padding length."""
    from models import build_model

    torch.manual_seed(0)
    model = build_model(
        "bilstm_attn", vocab_size=20, embed_dim=8, hidden_dim=8, num_layers=2,
        dropout=0.0, num_classes=3, task="classification", pad_id=0, use_attention=True,
    )
    model.eval()
    seq_a = [5, 6, 7]
    seq_b = [8, 9]
    ids_single = torch.tensor([seq_a], dtype=torch.long)
    with torch.no_grad():
        out_single = model(ids_single, attention_mask=ids_single.ne(0))
        attn_single = model.last_attn_weights[:, : len(seq_a)]
        ids_padded = torch.tensor([seq_a + [0, 0, 0], seq_b + [0, 0, 0, 0]], dtype=torch.long)
        mask = ids_padded.ne(0)
        out_padded = model(ids_padded, attention_mask=mask)
    assert torch.allclose(out_single[0], out_padded[0], atol=1e-5)
    assert torch.allclose(attn_single[0], model.last_attn_weights[0, : len(seq_a)], atol=1e-5)


def test_train_bilstm_without_attention_and_predictor(tmp_path):
    out = tmp_path / "bilstm_plain"
    _run_train([
        "--dataset", "sample", "--model", "bilstm", "--task", "classification",
        "--epochs", "1", "--batch_size", "8", "--out_dir", str(out),
    ])
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_kwargs"]["use_attention"] is False
    predictor = Predictor.load(out / "best_model.pt", device="cpu")
    res = predictor.predict_texts(["What is 2 + 2? [SEP] 3 [SEP] 4"])[0]
    assert 0.0 <= res["score"] <= 1.0
    assert res["attention"] is None


def test_build_results_skips_incomplete_runs(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_results

    good = tmp_path / "good"
    good.mkdir()
    metrics = {"dataset": "dtqdc", "task": "regression", "model": "mean", "input_mode": "qo", "seed": 42, "test_metrics": {"rmse": 0.1}}
    (good / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (good / "config.json").write_text(json.dumps({}), encoding="utf-8")
    (good / "model_card.json").write_text(json.dumps({}), encoding="utf-8")
    (good / "predictions_test.csv").write_text("id,y_true_label,y_true_class,y_pred_class,y_pred_score\n", encoding="utf-8")
    (good / "_SUCCESS.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    runs = build_results.load_runs(tmp_path)
    assert [r["run"] for r in runs] == ["good"]
    # Missing _SUCCESS marker on a legacy/edge-complete run can be backfilled.
    from utils import ensure_success_marker

    (good / "_SUCCESS.json").unlink()
    assert ensure_success_marker(good) is True
    assert (good / "_SUCCESS.json").exists()
    assert ensure_success_marker(good) is False


def test_resume_config_mismatch_restarts_fresh(tmp_path, capsys):
    out = tmp_path / "mismatch_run"
    base_args = [
        "--dataset", "sample", "--model", "bilstm_attn", "--task", "regression",
        "--epochs", "1", "--batch_size", "8", "--out_dir", str(out),
    ]
    _run_train(base_args)
    assert (out / "_SUCCESS.json").exists()
    # Simulate an interrupted run: checkpoint/best/history remain, final outputs absent.
    for fname in ["_SUCCESS.json", "metrics.json", "predictions_test.csv", "model_card.json"]:
        (out / fname).unlink()
    # Changing a training-critical hyperparameter while resuming must NOT silently load
    # the old optimizer state; the run restarts cleanly from scratch.
    _run_train([
        "--dataset", "sample", "--model", "bilstm_attn", "--task", "regression",
        "--epochs", "1", "--batch_size", "4", "--resume", "--out_dir", str(out),
    ])
    printed = capsys.readouterr().out
    assert "resume checkpoint config mismatch" in printed
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["resolved_hyperparams"]["batch_size"] == 4
    assert (out / "_SUCCESS.json").exists()
    hist = pd.read_csv(out / "history.csv")
    assert hist["epoch"].tolist() == [1]


def test_ordinal_ensemble_boundary_average(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_results

    runs = []
    for seed, boundary in [(42, [[0.9, 0.4], [0.9, 0.7]]), (43, [[0.8, 0.6], [0.8, 0.7]])]:
        rdir = tmp_path / f"run_seed{seed}"
        rdir.mkdir()
        pd.DataFrame(
            {
                "id": ["1", "2"],
                "y_true_label": [0.5, 1.0],
                "y_true_class": [1, 2],
                "y_pred_class": [1, 2],
                "y_pred_name": ["medium", "hard"],
                "y_pred_score": [0.5, 1.0],
                "boundary_0": [r[0] for r in boundary],
                "boundary_1": [r[1] for r in boundary],
            }
        ).to_csv(rdir / "predictions_test.csv", index=False)
        (rdir / "config.json").write_text(
            json.dumps({"num_classes": 3, "class_score_centers": [0.0, 0.5, 1.0]}), encoding="utf-8"
        )
        runs.append(
            {
                "run": f"run_seed{seed}", "run_dir": str(rdir), "dataset": "qdiff", "task": "ordinal",
                "model": "bilstm_attn", "input_mode": "q", "seed": seed,
            }
        )
    ens = build_results.compute_ensembles(runs, tmp_path)
    assert ens is not None and len(ens) == 1
    row = ens.iloc[0]
    # avg boundary row1 = [0.85, 0.5] -> level 1; row2 = [0.85, 0.7] -> level 2 -> accuracy 1.0
    assert row["method"] == "mean_boundary_threshold"
    assert row["n_seeds"] == 2
    assert abs(row["accuracy"] - 1.0) < 1e-9


def test_sigmoid_mse_loss_matches_eval_decode():
    crit = train._SigmoidLoss(torch.nn.MSELoss())
    logits = torch.zeros(2, dtype=torch.float32)
    targets = torch.ones(2, dtype=torch.float32)
    # sigmoid(0)=0.5 -> MSE=(0.5-1)^2=0.25
    assert abs(float(crit(logits, targets)) - 0.25) < 1e-6


def test_coral_probs_valid():
    probs = coral_probs_np(np.array([[2.0, 0.0, -2.0], [-5.0, 5.0, 1.0]]), num_classes=4)
    assert probs.shape == (2, 4)
    assert np.all(probs >= 0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def test_prepare_sample_dataset(tmp_path):
    proc = tmp_path / "processed"
    out_dir = prepare_dataset("sample", processed_dir=proc)
    assert (out_dir / "train.csv").exists()
    meta, splits = load_dataset_bundle("sample", processed_dir=proc, auto_prepare=False)
    assert meta["num_classes"] == 3
    assert len(meta["class_score_centers"]) == 3
    assert len(splits["train"]) == 18
    assert len(splits["val"]) == 6
    assert len(splits["test"]) == 6
    assert set(splits["train"]["class_label"].unique()) == {0, 1, 2}


# ---------------------------------------------------------------------------
# Training smoke + predictor + resume
# ---------------------------------------------------------------------------
def _run_train(args):
    rc = train.main(args)
    assert rc == 0


def test_train_baselines(tmp_path):
    out = tmp_path / "mean_reg"
    _run_train(["--dataset", "sample", "--model", "mean", "--task", "regression", "--out_dir", str(out)])
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert "test_metrics" in m and "rmse" in m["test_metrics"]
    assert (out / "predictions_test.csv").exists()

    out2 = tmp_path / "tfidf_cls"
    _run_train([
        "--dataset", "sample", "--model", "tfidf_logreg", "--task", "classification",
        "--out_dir", str(out2),
    ])
    m2 = json.loads((out2 / "metrics.json").read_text(encoding="utf-8"))
    assert "macro_f1" in m2["test_metrics"]
    assert (out2 / "baseline_model.joblib").exists()


@pytest.mark.parametrize("task", ["regression", "classification", "ordinal"])
def test_train_bilstm_attn_and_predictor(tmp_path, task):
    out = tmp_path / f"bilstm_{task}"
    _run_train([
        "--dataset", "sample", "--model", "bilstm_attn", "--task", task,
        "--epochs", "2", "--batch_size", "8", "--out_dir", str(out),
    ])
    assert (out / "best_model.pt").exists()
    assert (out / "model_card.json").exists()
    assert (out / "_SUCCESS.json").exists()
    assert (out / "loss_curve.png").exists()
    assert (out / "history.csv").exists()
    assert is_run_complete(out)
    pred_df = pd.read_csv(out / "predictions_test.csv")
    assert len(pred_df) == 6
    assert "y_pred_score" in pred_df.columns
    if task != "regression":
        assert "prob_0" in pred_df.columns

    predictor = Predictor.load(out / "best_model.pt", device="cpu")
    res = predictor.predict_texts(["What is 2 + 2? [SEP] 3 [SEP] 4 [SEP] 5 [SEP] 6"])
    assert len(res) == 1
    r = res[0]
    assert 0.0 <= r["score"] <= 1.0
    assert 0 <= r["level"] < 3
    assert r["attention"] and len(r["attention"]) > 0
    if task == "regression":
        assert r["probs"] is None
    else:
        assert len(r["probs"]) == 3


def test_completed_run_is_skipped_without_retraining(tmp_path):
    out = tmp_path / "completed_run"
    args = [
        "--dataset", "sample", "--model", "bilstm_attn", "--task", "regression",
        "--epochs", "1", "--batch_size", "8", "--out_dir", str(out),
    ]
    _run_train(args)
    assert is_run_complete(out) and (out / "_SUCCESS.json").exists()
    history_before = (out / "history.csv").read_text(encoding="utf-8")
    mtime_before = (out / "checkpoint.pt").stat().st_mtime_ns
    # Re-running with --resume must skip the completed run and not modify its artifacts.
    _run_train(args + ["--resume"])
    assert (out / "history.csv").read_text(encoding="utf-8") == history_before
    assert (out / "checkpoint.pt").stat().st_mtime_ns == mtime_before
    # If output artifacts are incomplete (even with a stale marker), the run is NOT complete.
    (out / "metrics.json").unlink()
    assert not is_run_complete(out)
    (out / "metrics.json").write_text("{}", encoding="utf-8")
    (out / "_SUCCESS.json").unlink()
    (out / "model_card.json").unlink()
    assert not is_run_complete(out)


def test_resume_training(tmp_path):
    out = tmp_path / "resume_run"
    base_args = [
        "--dataset", "sample", "--model", "bilstm_attn", "--task", "regression",
        "--batch_size", "8", "--out_dir", str(out),
    ]
    _run_train(base_args + ["--epochs", "1"])
    assert (out / "checkpoint.pt").exists()
    # Simulate an interrupted run: metrics/predictions from the finished epoch are removed.
    (out / "metrics.json").unlink()
    (out / "predictions_test.csv").unlink()
    _run_train(base_args + ["--epochs", "2", "--resume"])
    hist = pd.read_csv(out / "history.csv")
    assert hist["epoch"].tolist() == [1, 2]
    assert (out / "metrics.json").exists()
    assert (out / "_SUCCESS.json").exists()
    assert is_run_complete(out)


def test_run_experiments_transformer_checkpoint_default(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import argparse
    import run_experiments

    exps = run_experiments.build_experiments(["transformer"])
    assert len(exps) == 9
    assert len(run_experiments.build_experiments(["innovative_rnn"])) == 12
    assert len(run_experiments.build_experiments(["innovative_transformer"])) == 12
    assert len(run_experiments.build_experiments(["all"])) == 68
    exp = exps[0]
    ns = argparse.Namespace(
        device="cuda", max_samples=None, epochs=None, batch_size=None, force=False,
        no_transformer_checkpoint=False, amp_dtype="auto", save_every_minutes=10.0,
    )
    cmd = run_experiments.build_command(exp, ns, tmp_path / "run", backup_dir=tmp_path / "backup")
    assert cmd[1] == "-u"  # unbuffered child output for live training logs
    assert "--no-save_full_checkpoint" not in cmd
    assert "--backup_dir" in cmd
    ns.no_transformer_checkpoint = True
    cmd = run_experiments.build_command(exp, ns, tmp_path / "run")
    assert "--no-save_full_checkpoint" in cmd


def test_app_smoke():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception
    # Public pages should also render without exception
    for page in ["实验看板", "模型与数据", "批量预测"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception


@pytest.mark.skipif(os.environ.get("QDP_TEST_TRANSFORMER") != "1", reason="set QDP_TEST_TRANSFORMER=1 to run (uses tiny HF model)")
def test_transformer_tiny(tmp_path):
    out = tmp_path / "tiny_transformer"
    _run_train([
        "--dataset", "sample", "--model", "transformer", "--task", "regression",
        "--epochs", "1", "--batch_size", "4", "--max_len", "32",
        "--encoder_name", "hf-internal-testing/tiny-random-bert",
        "--out_dir", str(out),
    ])
    # Transformer saves a full checkpoint every epoch, but removes the large optimizer
    # checkpoint once the run is fully completed (saves ~1 GB per run on disk).
    assert not (out / "checkpoint.pt").exists()
    assert is_run_complete(out)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["monitor"] == "rmse"
    predictor = Predictor.load(out / "best_model.pt", device="cpu")
    res = predictor.predict_texts(["What is 2 + 2?"])
    assert len(res) == 1 and 0.0 <= res[0]["score"] <= 1.0
    # fp16 autocast path (used on GPU) must be finite too
    enc = predictor.tokenizer(["What is 2 + 2?"], padding=True, truncation=True, max_length=32, return_tensors="pt")
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        logits16 = predictor.model(enc["input_ids"].long(), attention_mask=enc["attention_mask"].long())
    assert torch.isfinite(logits16).all()


# ---------------------------------------------------------------------------
# Structured local-run robustness regression tests
# ---------------------------------------------------------------------------
def test_tfidf_baseline_truncates_to_max_len(tmp_path):
    long_text = " ".join(["word"] * 30)
    assert train._truncate_for_tfidf(long_text, 10).split() == ["word"] * 10
    assert train._truncate_for_tfidf("", 10) == ""
    assert train._truncate_for_tfidf("a b c", 0) == "a b c"  # disabled cap
    out_dir = tmp_path / "tfidf_trunc"
    _run_train([
        "--dataset", "sample", "--model", "tfidf_ridge", "--task", "regression",
        "--max_len", "8", "--out_dir", str(out_dir),
    ])
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["max_len"] == 8
    assert cfg["monitor"] == "rmse"
    assert is_run_complete(out_dir)


def test_resume_val_metrics_match_best_model(tmp_path):
    """Resuming after training must report the BEST epoch's val metrics, not the last epoch's."""
    out = tmp_path / "resume_best_metrics"
    args = [
        "--dataset", "sample", "--model", "bilstm_attn", "--task", "regression",
        "--epochs", "1", "--batch_size", "8", "--out_dir", str(out),
    ]
    _run_train(args)
    best_payload = torch.load(out / "best_model.pt", map_location="cpu", weights_only=False)
    ckpt_path = out / "checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # New checkpoints store the best epoch's metrics explicitly.
    assert ckpt.get("best_val_metrics") == best_payload.get("val_metrics")
    # Simulate a checkpoint whose last-epoch val_metrics are NOT the best epoch's.
    ckpt["val_metrics"] = {"rmse": 123.456}
    torch.save(ckpt, ckpt_path)
    for fname in ["_SUCCESS.json", "metrics.json", "predictions_test.csv", "model_card.json"]:
        (out / fname).unlink()
    _run_train(args + ["--resume"])
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["best_epoch"] == int(best_payload["epoch"])
    assert metrics["val_metrics"] == best_payload["val_metrics"]
    assert metrics["val_metrics"].get("rmse") != 123.456
    assert is_run_complete(out)


def test_early_stop_resume_does_not_train_extra_epochs(tmp_path, capsys):
    """If early stopping already ended training, resume must go straight to evaluation."""
    out = tmp_path / "early_stop_resume"
    args = [
        "--dataset", "sample", "--model", "bilstm_attn", "--task", "regression",
        "--epochs", "4", "--patience", "1", "--lr", "0", "--batch_size", "8",
        "--out_dir", str(out),
    ]
    _run_train(args)
    hist = pd.read_csv(out / "history.csv")
    # lr=0 -> weights frozen -> epoch 2 does not improve epoch 1 -> early stop.
    assert hist["epoch"].tolist() == [1, 2]
    for fname in ["_SUCCESS.json", "metrics.json", "predictions_test.csv", "model_card.json"]:
        (out / fname).unlink()
    capsys.readouterr()
    _run_train(args + ["--resume"])
    printed = capsys.readouterr().out
    assert "already exhausted" in printed
    hist2 = pd.read_csv(out / "history.csv")
    assert hist2["epoch"].tolist() == [1, 2]
    assert (out / "_SUCCESS.json").exists()
    assert is_run_complete(out)


def test_run_experiments_continues_after_failure(tmp_path, monkeypatch, capsys):
    import subprocess

    sys.path.insert(0, str(ROOT / "scripts"))
    import run_experiments

    exps = [
        {"name": "FAILRUN", "dataset": "sample", "model": "mean", "task": "regression",
         "input_mode": "qo", "seed": 42, "extra": {}},
        {"name": "OKRUN", "dataset": "sample", "model": "mean", "task": "regression",
         "input_mode": "qo", "seed": 43, "extra": {}},
    ]
    monkeypatch.setattr(run_experiments, "build_experiments", lambda stages: exps)
    calls = []

    def fake_run(cmd, check=True):
        calls.append(cmd)
        if "FAILRUN" in " ".join(cmd):
            raise subprocess.CalledProcessError(2, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_experiments.subprocess, "run", fake_run)
    rc = run_experiments.main(["--stage", "core", "--output_root", str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert rc == 1
    assert len(calls) == 2  # the second run still executed after the first failed
    assert "done=1" in out and "skipped=0" in out and "failed=1" in out
    assert "[failed runs] FAILRUN" in out
    assert (tmp_path / "runs" / "run_log.txt").exists()


def test_train_status_smoke(tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_status

    runs = tmp_path / "runs"
    completed = [
        "dtqdc_mean_regression_qo_seed42",
        "racepp_bilstm_attn_classification_qoc_seed42",
    ]
    for name in completed:
        d = runs / name
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"dataset": name.split("_")[0]}), encoding="utf-8")
        (d / "config.json").write_text(json.dumps({}), encoding="utf-8")
        (d / "model_card.json").write_text(json.dumps({}), encoding="utf-8")
        (d / "predictions_test.csv").write_text(
            "id,y_true_label,y_true_class,y_pred_class,y_pred_score\n", encoding="utf-8"
        )
        (d / "_SUCCESS.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    inprog = runs / "qdiff_bilstm_attn_classification_q_seed42"
    inprog.mkdir()
    (inprog / "checkpoint.pt").write_bytes(b"placeholder")

    rc = train_status.main(["--runs_dir", str(runs)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "completed=2/18" in out
    assert "in_progress=1" in out
    assert "qdiff_bilstm_attn_classification_q_seed42" in out


def test_build_command_resume_and_flags(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import argparse
    import run_experiments

    exps = run_experiments.build_experiments(["transformer"])
    exp = exps[0]
    run_dir = tmp_path / exp["name"]
    run_dir.mkdir(parents=True)
    ns = argparse.Namespace(
        device="cuda", max_samples=None, epochs=None, batch_size=8, force=False,
        no_transformer_checkpoint=False, keep_final_checkpoint=True,
    )
    # No checkpoint yet -> no --resume
    cmd = run_experiments.build_command(exp, ns, run_dir)
    assert "--resume" not in cmd
    assert "--keep_final_checkpoint" in cmd
    assert cmd[cmd.index("--batch_size") + 1] == "8"
    # Existing checkpoint (interrupted run) -> --resume is added automatically
    (run_dir / "checkpoint.pt").write_bytes(b"x")
    cmd = run_experiments.build_command(exp, ns, run_dir)
    assert "--resume" in cmd
    # --force disables automatic resume so the run restarts cleanly
    ns.force = True
    cmd = run_experiments.build_command(exp, ns, run_dir)
    assert "--resume" not in cmd


def test_local_env_and_runner_helpers(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import argparse
    import local_env
    import run_local

    info = local_env.gather_env()
    for key in ["python", "torch", "cuda_available", "gpus", "data", "disk_free_gb"]:
        assert key in info
    assert set(info["data"].keys()) == {"dtqdc", "racepp", "qdiff", "sample"}
    # JSON mode should be parseable and exit 0
    sys.path.insert(0, str(ROOT / "scripts"))
    import subprocess
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "local_env.py"), "--json"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT),
    )
    assert r.returncode == 0, r.stderr
    parsed = json.loads(r.stdout)
    assert "torch" in parsed and "cuda_available" in parsed

    ns = argparse.Namespace(
        output_root=str(tmp_path / "runs"), device="auto", datasets=["dtqdc"],
        models=["transformer"], batch_size=8, epochs=None, max_samples=None,
        force=False, fail_fast=True, keep_final_checkpoint=True,
        no_transformer_checkpoint=True, amp_dtype="auto", save_every_minutes=10.0,
    )
    cmd = run_local.build_stage_command(ns, "transformer")
    assert "--stage" in cmd and cmd[cmd.index("--stage") + 1] == "transformer"
    assert cmd[cmd.index("--datasets") + 1] == "dtqdc"
    assert cmd[cmd.index("--models") + 1] == "transformer"
    assert cmd[cmd.index("--batch_size") + 1] == "8"
    assert "--keep_final_checkpoint" in cmd and "--no_transformer_checkpoint" in cmd
    assert "--fail_fast" in cmd


# ---------------------------------------------------------------------------
# Innovative algorithms, mid-epoch/Drive resume, stacking & Colab hygiene tests
# ---------------------------------------------------------------------------
def test_psychometric_features_and_scaler():
    from models.features import (
        NUM_PSYCH_FEATURES,
        FeatureScaler,
        extract_psychometric_features,
        extract_psychometric_features_batch,
    )

    q = "Which statement about DNA replication is NOT true?"
    opts = ["It is semiconservative", "It requires DNA polymerase", "It occurs only in nucleus", "It uses RNA primer"]
    ctx = "DNA replication is a semiconservative biological process occurring in both prokaryotic and eukaryotic cells."

    f_q = extract_psychometric_features(q, opts, ctx, input_mode="q")
    f_qo = extract_psychometric_features(q, opts, ctx, input_mode="qo")
    f_qoc = extract_psychometric_features(q, opts, ctx, input_mode="qoc")
    assert f_q.shape == (NUM_PSYCH_FEATURES,)
    assert np.all(np.isfinite(f_qoc))
    assert f_q[8] == 1.0  # negation flag detected
    assert np.allclose(f_q[12:20], 0.0)  # options zeroed under input_mode='q'
    assert f_qo[12] == 4.0 and np.allclose(f_qo[20:26], 0.0)  # context zeroed under 'qo'
    assert f_qoc[20] > 0.0 and f_qoc[24] > 0.0

    batch = extract_psychometric_features_batch([q, "水的沸点是多少？"], [opts, ["80", "100"]], [ctx, ""], input_mode="qoc")
    assert batch.shape == (2, NUM_PSYCH_FEATURES)
    scaler = FeatureScaler().fit(batch)
    scaled = scaler.transform(batch)
    assert np.all(scaled <= 6.0) and np.all(scaled >= -6.0)
    restored = FeatureScaler.from_dict(scaler.to_dict())
    assert restored is not None
    assert np.allclose(scaled, restored.transform(batch), atol=1e-6)


def test_ordered_logit_head_and_losses():
    from models.ordinal import (
        BalancedOrdinalLoss,
        DifficultyRegressionLoss,
        OrderedLogitHead,
        compute_ordinal_pos_weights,
    )

    for k in (2, 5):
        head = OrderedLogitHead(in_dim=16, num_classes=k, dropout=0.1, num_msd=3).eval()
        x = torch.randn(4, 16)
        logits = head(x)
        assert logits.shape == (4, k - 1)
        probs = torch.sigmoid(logits)
        if k > 2:
            assert torch.all(probs[:, :-1] >= probs[:, 1:] - 1e-6)

    pos_w = compute_ordinal_pos_weights([0, 0, 1, 2, 4], num_classes=5)
    assert pos_w.shape == (4,)
    ord_crit = BalancedOrdinalLoss(num_classes=5, pos_weight=pos_w, drps_weight=0.3)
    loss_ord = ord_crit(torch.randn(5, 4, requires_grad=True), torch.tensor([0, 1, 2, 3, 4]))
    assert torch.isfinite(loss_ord)
    loss_ord.backward()

    reg_crit = DifficultyRegressionLoss(reg_loss="huber", rank_loss_weight=0.25)
    # Single-item batch must not NaN
    loss_single = reg_crit(torch.tensor([0.2], requires_grad=True), torch.tensor([0.5]))
    assert torch.isfinite(loss_single)
    loss_multi = reg_crit(torch.randn(6, requires_grad=True), torch.tensor([0.1, 0.2, 0.4, 0.6, 0.8, 0.9]))
    assert torch.isfinite(loss_multi)
    loss_multi.backward()


def test_ms_attn_net_padding_invariance_and_fp16():
    from models import build_model

    torch.manual_seed(0)
    model = build_model(
        "ms_attn_net", vocab_size=30, embed_dim=24, hidden_dim=16, num_layers=2,
        dropout=0.0, num_classes=3, task="ordinal", pad_id=0, use_psych_features=True,
    ).eval()
    seq_a = [5, 6, 7, 8]
    seq_b = [9, 10]
    feats = torch.randn(2, 26)
    with torch.no_grad():
        out_single = model(torch.tensor([seq_a], dtype=torch.long), features=feats[:1])
        attn_single = model.last_attn_weights[:, : len(seq_a)]
        ids_pad = torch.tensor([seq_a + [0, 0, 0, 0], seq_b + [0, 0, 0, 0, 0, 0]], dtype=torch.long)
        out_pad = model(ids_pad, attention_mask=ids_pad.ne(0), features=feats)
    assert torch.allclose(out_single[0], out_pad[0], atol=1e-5)
    assert torch.allclose(attn_single[0], model.last_attn_weights[0, : len(seq_a)], atol=1e-5)

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        out_fp16 = model(ids_pad, attention_mask=ids_pad.ne(0), features=feats)
    assert torch.isfinite(out_fp16).all()
    assert model.last_attn_weights.dtype == torch.float32
    assert torch.allclose(model.last_attn_weights.sum(dim=1), torch.ones(2), atol=1e-5)


@pytest.mark.parametrize("task", ["regression", "classification", "ordinal"])
def test_train_ms_attn_net_and_predictor(tmp_path, task):
    out = tmp_path / f"ms_attn_{task}"
    _run_train([
        "--dataset", "sample", "--model", "ms_attn_net", "--task", task,
        "--epochs", "2", "--batch_size", "6", "--embed_dim", "32", "--hidden_dim", "24",
        "--out_dir", str(out),
    ])
    assert is_run_complete(out)
    assert (out / "predictions_val.csv").exists()
    assert (out / "predictions_test.csv").exists()
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["unseen_test_count"] == 6
    assert metrics["test_metrics_unseen"] is not None

    predictor = Predictor.load(out / "best_model.pt", device="cpu")
    res = predictor.predict_components(
        ["Which statement about DNA replication is NOT true?"],
        ["It is semiconservative\nIt requires DNA polymerase\nIt occurs only in nucleus\nIt uses RNA primer"],
        [""],
    )[0]
    assert 0.0 <= res["score"] <= 1.0
    assert res["attention"] and len(res["attention"]) > 0
    assert res["psych_features"] is not None and "q_negation_flag" in res["psych_features"]


@pytest.mark.skipif(os.environ.get("QDP_TEST_TRANSFORMER") != "1", reason="set QDP_TEST_TRANSFORMER=1 to run (uses tiny HF model)")
@pytest.mark.parametrize("task", ["regression", "ordinal"])
def test_qdp_transformer_tiny(tmp_path, task):
    out = tmp_path / f"qdp_tf_{task}"
    _run_train([
        "--dataset", "sample", "--model", "qdp_transformer", "--task", task,
        "--epochs", "1", "--batch_size", "4", "--max_len", "32",
        "--encoder_name", "hf-internal-testing/tiny-random-bert",
        "--out_dir", str(out),
    ])
    assert not (out / "checkpoint.pt").exists()
    assert is_run_complete(out)
    assert (out / "predictions_val.csv").exists()
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_kwargs"]["residual_pool"] is True
    predictor = Predictor.load(out / "best_model.pt", device="cpu")
    res = predictor.predict_components(["What is 2 + 2?"], ["3\n4\n5\n6"], [""])[0]
    assert 0.0 <= res["score"] <= 1.0
    assert res["attention"] and len(res["attention"]) > 0
    assert res["psych_features"] is not None


def test_mid_epoch_checkpoint_and_backup_dir_resume(tmp_path, monkeypatch, capsys):
    import shutil
    from models.ordinal import DifficultyRegressionLoss

    out = tmp_path / "local_run"
    backup = tmp_path / "drive_backup_run"

    orig_forward = DifficultyRegressionLoss.forward
    calls = {"n": 0}

    def crash_on_third(self, logits, targets):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated colab disconnect mid-epoch")
        return orig_forward(self, logits, targets)

    monkeypatch.setattr(DifficultyRegressionLoss, "forward", crash_on_third)
    base_args = [
        "--dataset", "sample", "--model", "ms_attn_net", "--task", "regression",
        "--epochs", "1", "--batch_size", "4", "--embed_dim", "24", "--hidden_dim", "16",
        "--save_every_steps", "2", "--out_dir", str(out), "--backup_dir", str(backup),
    ]
    with pytest.raises(RuntimeError, match="simulated colab disconnect"):
        train.main(base_args)

    # Mid-epoch checkpoint must have been saved & synced to backup_dir at step 2 (8 samples)
    assert (backup / "checkpoint.pt").exists()
    ckpt = torch.load(backup / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt["in_epoch"] is True
    assert ckpt["epoch"] == 1
    assert ckpt["epoch_samples_seen"] == 8

    # Wipe local workspace completely to simulate fresh Colab runtime
    shutil.rmtree(out)
    monkeypatch.setattr(DifficultyRegressionLoss, "forward", orig_forward)
    capsys.readouterr()

    _run_train(base_args + ["--resume"])
    printed = capsys.readouterr().out
    assert "mid-epoch at epoch 1 (8/18 samples)" in printed
    assert is_run_complete(out)
    assert is_run_complete(backup)

    # Subsequent resume after wiping local workspace skips immediately from backup_dir
    shutil.rmtree(out)
    capsys.readouterr()
    _run_train(base_args + ["--resume"])
    assert "already finished" in capsys.readouterr().out


def test_existing_saved_models_backward_compat():
    dt_ckpt = ROOT / "saved_models" / "dtqdc" / "bilstm_attn_regression_qo_seed42" / "best_model.pt"
    qd_ckpt = ROOT / "saved_models" / "qdiff" / "bilstm_attn_ordinal_q_seed42" / "best_model.pt"
    for p in (dt_ckpt, qd_ckpt):
        if p.exists():
            pred = Predictor.load(p, device="cpu")
            res = pred.predict_components(["测试题目"], ["A\nB"], [""])[0]
            assert 0.0 <= res["score"] <= 1.0


def test_cross_model_ensemble_and_unseen_aggregation(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_results

    runs = []
    for model, v_scores, t_scores in [
        ("bilstm_attn", [0.2, 0.8], [0.25, 0.75]),
        ("ms_attn_net", [0.1, 0.9], [0.12, 0.88]),
    ]:
        rdir = tmp_path / model
        rdir.mkdir()
        pd.DataFrame(
            {"id": ["1", "2"], "y_true_label": [0.1, 0.9], "y_true_class": [0, 2], "y_pred_class": [0, 2], "y_pred_name": ["e", "h"], "y_pred_score": v_scores}
        ).to_csv(rdir / "predictions_val.csv", index=False)
        pd.DataFrame(
            {"id": ["1", "2"], "y_true_label": [0.1, 0.9], "y_true_class": [0, 2], "y_pred_class": [0, 2], "y_pred_name": ["e", "h"], "y_pred_score": t_scores}
        ).to_csv(rdir / "predictions_test.csv", index=False)
        (rdir / "config.json").write_text(
            json.dumps({"num_classes": 3, "class_score_centers": [0.0, 0.5, 1.0], "label_thresholds": [0.25, 0.75]}),
            encoding="utf-8",
        )
        runs.append({
            "run": model, "run_dir": str(rdir), "dataset": "sample", "task": "regression",
            "model": model, "input_mode": "qo", "seed": 42,
            "test_metrics_unseen": {"rmse": 0.1}, "unseen_test_count": 2, "total_test_count": 2,
        })

    cross = build_results.compute_cross_model_ensembles(runs, tmp_path)
    assert cross is not None and len(cross) == 1
    assert cross.iloc[0]["rmse"] <= 0.15
    unseen = build_results.aggregate_unseen(runs)
    assert unseen is not None and len(unseen) == 2


def test_colab_bundle_and_notebook_valid(tmp_path):
    import zipfile
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_colab_bundle

    nb_path = ROOT / "colab" / "QDP_Colab_Training.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 10

    out_zip = tmp_path / "bundle.zip"
    n_files, _ = make_colab_bundle.build_bundle(out_zip, ROOT)
    assert n_files >= 20 and out_zip.exists()
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
    assert "train.py" in names
    assert "models/ms_attn_net.py" in names
    assert "models/qdp_transformer.py" in names
    assert "colab/QDP_Colab_Training.ipynb" in names
    assert not any(n.startswith(("data/raw/", "data/processed/", ".venv/", ".cache/", "saved_models/")) for n in names)


def test_sample_class_weights_and_balanced_ordinal_loss():
    from models.ordinal import BalancedOrdinalLoss, compute_ordinal_sample_class_weights

    # Balanced training split must receive exact weight 1.0 per class (zero threshold bias).
    w_bal = compute_ordinal_sample_class_weights([0, 0, 1, 1, 2, 2], num_classes=3)
    assert torch.allclose(w_bal, torch.ones(3), atol=1e-6)

    # Imbalanced split stays mildly bounded within [0.75, 1.5] and finite.
    labels = [0] * 100 + [1] * 100 + [2] * 15
    w_imb = compute_ordinal_sample_class_weights(labels, num_classes=3)
    assert w_imb.shape == (3,)
    assert float(w_imb.min()) >= 0.75 - 1e-6
    assert float(w_imb.max()) <= 1.5 + 1e-6
    assert float(w_imb[2]) > float(w_imb[0])

    crit = BalancedOrdinalLoss(num_classes=3, class_weight=w_imb, drps_weight=0.3)
    logits = torch.randn(6, 2, requires_grad=True)
    y = torch.tensor([0, 0, 1, 1, 2, 2])
    loss = crit(logits, y)
    assert torch.isfinite(loss)
    loss.backward()


def test_load_pretrained_encoder_recovers_from_corrupt_cache(monkeypatch):
    import transformers
    from models.transformer_model import load_pretrained_encoder

    calls = []
    sentinel = object()

    def fake_from_pretrained(name, local_files_only=False, force_download=False, **kwargs):
        calls.append((name, local_files_only, force_download))
        if force_download:
            return sentinel
        raise RuntimeError("Error while deserializing header: header too large")

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", staticmethod(fake_from_pretrained))
    res = load_pretrained_encoder("dummy/model")
    assert res is sentinel
    assert calls == [
        ("dummy/model", True, False),
        ("dummy/model", False, False),
        ("dummy/model", False, True),
    ]


def test_run_colab_hf_cache_not_on_drive():
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_colab

    hf_dir = run_colab.get_hf_cache_dir()
    assert "/content/drive" not in hf_dir.as_posix()


def test_resolve_amp_prefers_native_fp16_on_t4_and_bf16_on_l4(monkeypatch):
    cuda_dev = torch.device("cuda")

    # Simulate Tesla T4 (sm_75, no hardware BF16)
    monkeypatch.setattr(train, "_native_bf16_supported", lambda: False)
    amp_b, dt_b, sc_b = train._resolve_amp(cuda_dev, True, "auto", "bert-base-chinese")
    assert (amp_b, dt_b, sc_b) == (True, torch.float16, True)
    amp_d, dt_d, sc_d = train._resolve_amp(cuda_dev, True, "auto", "microsoft/deberta-v3-base")
    assert (amp_d, dt_d, sc_d) == (False, torch.float32, False)

    # Simulate L4 / A100 (sm_80+, hardware BF16)
    monkeypatch.setattr(train, "_native_bf16_supported", lambda: True)
    amp_lb, dt_lb, sc_lb = train._resolve_amp(cuda_dev, True, "auto", "bert-base-chinese")
    assert (amp_lb, dt_lb, sc_lb) == (True, torch.bfloat16, False)
    # DeBERTa-v3 in transformers 5.x stays in FP32 (+ TF32) under auto even on L4/A100 to prevent NaN.
    amp_l, dt_l, sc_l = train._resolve_amp(cuda_dev, True, "auto", "microsoft/deberta-v3-base")
    assert (amp_l, dt_l, sc_l) == (False, torch.float32, False)
    # Explicit override remains respected.
    amp_exp, dt_exp, sc_exp = train._resolve_amp(cuda_dev, True, "bf16", "microsoft/deberta-v3-base")
    assert (amp_exp, dt_exp, sc_exp) == (True, torch.bfloat16, False)


def test_qdp_transformer_calibrated_defaults_and_inits():
    from models.features import GatedFeatureFusion
    from models.ordinal import OrderedLogitHead

    res_qdp_reg = train._resolve(
        train.parse_args(["--dataset", "sample", "--model", "qdp_transformer", "--task", "regression"])
    )["args"]
    assert res_qdp_reg.llrd == 0.95
    assert res_qdp_reg.head_lr_mult == 2.5
    assert res_qdp_reg.reg_loss == "mse"
    assert res_qdp_reg.rank_loss_weight == 0.03
    assert res_qdp_reg.aux_ordinal_weight == 0.02

    res_qdp_ord = train._resolve(
        train.parse_args(["--dataset", "sample", "--model", "qdp_transformer", "--task", "ordinal"])
    )["args"]
    assert res_qdp_ord.llrd == 0.95
    assert res_qdp_ord.head_lr_mult == 2.5
    assert res_qdp_ord.drps_weight == 0.2

    res_ms_reg = train._resolve(
        train.parse_args(["--dataset", "sample", "--model", "ms_attn_net", "--task", "regression"])
    )["args"]
    assert res_ms_reg.reg_loss == "huber"
    assert res_ms_reg.rank_loss_weight == 0.25
    assert res_ms_reg.aux_ordinal_weight == 0.15

    res_ms_ord = train._resolve(
        train.parse_args(["--dataset", "sample", "--model", "ms_attn_net", "--task", "ordinal"])
    )["args"]
    assert res_ms_ord.drps_weight == 0.3

    fusion = GatedFeatureFusion(32, 26)
    assert torch.allclose(fusion.gate.bias, torch.full_like(fusion.gate.bias, -2.0))

    head = OrderedLogitHead(16, num_classes=5)
    assert abs(float(head.get_cutpoints().mean().item())) < 1e-3


def test_get_tokenizer_protobuf_mismatch_fast_fail(monkeypatch):
    import transformers
    from models.transformer_model import get_tokenizer

    calls = []

    def fake_from_pretrained(name, local_files_only=False, force_download=False, use_fast=True, **kwargs):
        calls.append((name, local_files_only, force_download, use_fast))
        raise ValueError("Error parsing line b'\\x0e' in /tmp/spm.model")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(fake_from_pretrained))
    with pytest.raises(RuntimeError, match="protobuf>=7.36.1"):
        get_tokenizer("microsoft/deberta-v3-base")
    assert all(not c[2] for c in calls)


def test_dynamic_transformer_collate_trims_padding():
    batch = [
        {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            "attention_mask": torch.tensor([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            "labels": torch.tensor(1),
            "features": torch.ones(26),
            "aux_labels": torch.tensor(1),
        },
        {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            "attention_mask": torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            "labels": torch.tensor(2),
            "features": torch.zeros(26),
            "aux_labels": torch.tensor(2),
        },
    ]
    out = train._collate_transformer(batch)
    assert out["input_ids"].shape == (2, 16)
    assert out["attention_mask"].shape == (2, 16)
    assert int(out["attention_mask"].sum().item()) == 15
    assert out["features"].shape == (2, 26)
    assert out["aux_labels"].tolist() == [1, 2]

    full_batch = [
        {
            "input_ids": torch.ones(20, dtype=torch.long),
            "attention_mask": torch.ones(20, dtype=torch.long),
            "labels": torch.tensor(0),
        }
    ]
    out_full = train._collate_transformer(full_batch)
    assert out_full["input_ids"].shape == (1, 20)


def test_resume_discards_corrupted_nan_checkpoint(tmp_path, capsys):
    out = tmp_path / "nan_local"
    backup = tmp_path / "nan_backup"
    args = [
        "--dataset", "sample", "--model", "ms_attn_net", "--task", "regression",
        "--epochs", "1", "--batch_size", "8", "--embed_dim", "24", "--hidden_dim", "16",
        "--out_dir", str(out), "--backup_dir", str(backup),
    ]
    _run_train(args)
    for target in (out, backup):
        ckpt_file = target / "checkpoint.pt"
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        first_key = next(k for k, v in ckpt["model_state"].items() if torch.is_tensor(v) and v.is_floating_point())
        ckpt["model_state"][first_key] = torch.full_like(ckpt["model_state"][first_key], float("nan"))
        torch.save(ckpt, ckpt_file)
        for fname in ["_SUCCESS.json", "metrics.json", "predictions_test.csv", "model_card.json"]:
            p = target / fname
            if p.exists():
                p.unlink()
    capsys.readouterr()
    _run_train(args + ["--resume"])
    printed = capsys.readouterr().out
    assert "non-finite" in printed
    assert is_run_complete(out) and is_run_complete(backup)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert np.isfinite(metrics["test_metrics"]["rmse"])


def test_nan_loss_aborts_fast_without_corrupt_checkpoint(tmp_path, monkeypatch):
    out = tmp_path / "nan_abort"
    monkeypatch.setattr(train, "_calc_loss", lambda *a, **kw: torch.tensor(float("nan"), requires_grad=True))
    with pytest.raises(RuntimeError, match="consecutive non-finite"):
        train.main([
            "--dataset", "sample", "--model", "ms_attn_net", "--task", "regression",
            "--epochs", "1", "--batch_size", "2", "--embed_dim", "16", "--hidden_dim", "16",
            "--save_every_steps", "1", "--out_dir", str(out),
        ])
    assert not (out / "checkpoint.pt").exists()


def test_l4_auto_batch_size_and_lr_scaling(monkeypatch):
    # This unit test exercises hardware defaults without downloading RACE++.
    monkeypatch.setattr(train, "load_dataset_bundle", lambda name, **kw: ({"num_classes": 3}, {}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # Simulate NVIDIA L4 (23.7 GB)
    monkeypatch.setattr(train, "_gpu_total_vram_gb", lambda: 23.7)
    res_l4 = train._resolve(
        train.parse_args(["--dataset", "racepp", "--model", "qdp_transformer", "--task", "ordinal"])
    )["args"]
    assert res_l4.encoder_name == "roberta-base"
    assert res_l4.batch_size == 32
    assert res_l4.grad_accum_steps == 1
    assert res_l4.grad_checkpointing is False
    assert res_l4.lr == 3e-5

    # Simulate Tesla T4 (15.6 GB)
    monkeypatch.setattr(train, "_gpu_total_vram_gb", lambda: 15.6)
    res_t4 = train._resolve(
        train.parse_args(["--dataset", "racepp", "--model", "qdp_transformer", "--task", "ordinal"])
    )["args"]
    assert res_t4.encoder_name == "roberta-base"
    assert res_t4.batch_size == 16
    assert res_t4.grad_accum_steps == 2
    assert res_t4.grad_checkpointing is True
    assert res_t4.lr == 3e-5


def test_length_bucketed_order_is_valid_permutation():
    rng = np.random.RandomState(0)
    lengths = rng.randint(16, 321, size=120)
    bs = 16
    order = train._make_length_bucketed_order(lengths, batch_size=bs, mega_mult=10)
    assert len(order) == 120
    assert set(order) == set(range(120))

    def _padded_tokens(idx_list):
        total = 0
        for s in range(0, len(idx_list), bs):
            chunk = idx_list[s : s + bs]
            max_l = int(lengths[chunk].max())
            total += len(chunk) * (((max_l + 7) // 8) * 8)
        return total

    rand_order = rng.permutation(120).tolist()
    assert _padded_tokens(order) < _padded_tokens(rand_order)


def test_run_experiments_encoder_change_triggers_rerun(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_experiments

    d = tmp_path / "old_run"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"encoder_name": "microsoft/deberta-v3-base"}), encoding="utf-8")
    assert run_experiments._completed_encoder_matches(d, "roberta-base") is False
    assert run_experiments._completed_encoder_matches(d, "microsoft/deberta-v3-base") is True
    assert run_experiments._completed_encoder_matches(d, None) is True


def test_build_results_separates_ablations_and_fast_qwk(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_results
    from utils import compute_classification_metrics

    assert build_results._resolve_model_variant("ms_attn_net", "racepp_ms_attn_net_ordinal_qoc_seed42", {}) == ("ms_attn_net", False)
    assert build_results._resolve_model_variant("ms_attn_net", "racepp_ms_attn_net_ordinal_qoc_nopsych_seed42", {}) == ("ms_attn_net_nopsych", True)
    assert build_results._resolve_model_variant("ms_attn_net", "dtqdc_ms_attn_net_regression_qo_nomtl_seed42", {}) == ("ms_attn_net_nomtl", True)
    assert build_results._resolve_model_variant(
        "qdp_transformer", "dtqdc_qdp_transformer_ordinal_qo_seed42", {"model_kwargs": {"use_psych_features": False}}
    ) == ("qdp_transformer_nopsych", True)

    # Verify vectorized objective helper matches sklearn metrics on 3-class and 5-class (with zero-count classes).
    for K, yt, yp in [
        (3, np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 1, 2, 0])),
        (5, np.array([0, 0, 1, 2, 2, 4]), np.array([0, 1, 1, 2, 4, 4])),
        (3, np.array([1, 1, 1]), np.array([1, 1, 1])),
    ]:
        fast_f1, fast_qwk, fast_mae = build_results._fast_ord_objective_metrics(yt, yp, K)
        ref = compute_classification_metrics(yt, yp, K)
        assert abs(fast_f1 - ref["macro_f1"]) < 1e-12
        assert abs(fast_qwk - ref["qwk"]) < 1e-12
        assert abs(fast_mae - ref["ordinal_mae"]) < 1e-12

    runs_root = tmp_path / "runs"
    specs = [
        ("racepp_ms_attn_net_ordinal_qoc_seed42", "ms_attn_net", 42, [0.8, 0.2], [0.9, 0.1], 0.74, {}),
        ("racepp_ms_attn_net_ordinal_qoc_seed43", "ms_attn_net", 43, [0.75, 0.25], [0.85, 0.15], 0.76, {}),
        ("racepp_ms_attn_net_ordinal_qoc_nopsych_seed42", "ms_attn_net", 42, [0.6, 0.4], [0.7, 0.3], 0.60, {"use_psych_features": False}),
        ("racepp_bilstm_attn_ordinal_qoc_seed42", "bilstm_attn", 42, [0.7, 0.3], [0.8, 0.2], 0.70, {}),
    ]
    for name, base_model, seed, v_b0, t_b0, acc, mkw in specs:
        rdir = runs_root / name
        rdir.mkdir(parents=True)
        cfg = {"num_classes": 3, "class_score_centers": [0.0, 0.5, 1.0], "model_kwargs": mkw}
        (rdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (rdir / "model_card.json").write_text(json.dumps({"model": base_model}), encoding="utf-8")
        (rdir / "metrics.json").write_text(
            json.dumps({
                "dataset": "racepp", "task": "ordinal", "model": base_model,
                "input_mode": "qoc", "seed": seed, "test_metrics": {"accuracy": acc},
            }),
            encoding="utf-8",
        )
        for fname, b0 in [("predictions_val.csv", v_b0), ("predictions_test.csv", t_b0)]:
            pd.DataFrame({
                "id": ["a", "b"], "y_true_label": [0.5, 0.0], "y_true_class": [1, 0],
                "y_pred_class": [1, 0], "y_pred_name": ["m", "e"],
                "boundary_0": b0, "boundary_1": [0.1, 0.05],
                "prob_0": [1.0 - b0[0], 1.0 - b0[1]], "prob_1": [b0[0] - 0.1, b0[1] - 0.05], "prob_2": [0.1, 0.05],
            }).to_csv(rdir / fname, index=False)
        (rdir / "_SUCCESS.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")

    runs = build_results.load_runs(runs_root)
    assert len(runs) == 4
    _, df_mean = build_results.aggregate(runs)
    assert set(df_mean["model"]) == {"bilstm_attn", "ms_attn_net", "ms_attn_net_nopsych"}
    ms_row = df_mean[df_mean["model"] == "ms_attn_net"].iloc[0]
    assert int(ms_row["n_seeds"]) == 2
    assert abs(float(ms_row["accuracy_mean"]) - 0.75) < 1e-12
    ab_row = df_mean[df_mean["model"] == "ms_attn_net_nopsych"].iloc[0]
    assert int(ab_row["n_seeds"]) == 1
    assert abs(float(ab_row["accuracy_mean"]) - 0.60) < 1e-12

    pred_cache = {}
    df_ens = build_results.compute_ensembles(runs, tmp_path, pred_cache=pred_cache)
    assert df_ens is not None and len(df_ens) == 1
    assert df_ens.iloc[0]["model"] == "ms_attn_net+ensemble"
    assert int(df_ens.iloc[0]["n_seeds"]) == 2

    df_cross = build_results.compute_cross_model_ensembles(runs, tmp_path, pred_cache=pred_cache)
    assert df_cross is not None and len(df_cross) == 1
    assert int(df_cross.iloc[0]["n_models"]) == 2
    assert "nopsych" not in str(df_cross.iloc[0]["weights"])


def test_pack_outputs_cleans_stale_tmp(tmp_path):
    import zipfile
    sys.path.insert(0, str(ROOT / "scripts"))
    import pack_outputs

    runs_root = tmp_path / "runs"
    run_dir = runs_root / "sample_mean_regression_qo_seed42"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps({"dataset": "sample", "model": "mean"}), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")
    (run_dir / "model_card.json").write_text(json.dumps({"model": "mean"}), encoding="utf-8")
    (run_dir / "predictions_test.csv").write_text("id,y_true_label,y_true_class,y_pred_class,y_pred_score\n", encoding="utf-8")
    (run_dir / "_SUCCESS.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "summary_table.md").write_text("# ok\n", encoding="utf-8")
    out_zip = results_dir / "out.zip"
    stale_tmp = results_dir / ".out.zip.99999.tmp"
    stale_tmp.write_bytes(b"stale")

    rc = pack_outputs.main([
        "--runs_dir", str(runs_root),
        "--results_dir", str(results_dir),
        "--out_zip", str(out_zip),
    ])
    assert rc == 0
    assert out_zip.exists()
    assert not stale_tmp.exists()
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    assert "results/RUN_OUTPUTS_MANIFEST.json" in names
    assert "results/summary_table.md" in names
    assert "results/runs/sample_mean_regression_qo_seed42/metrics.json" in names


def test_run_colab_skips_finalize_on_interrupt(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_colab

    calls = []

    def fake_streaming(cmd, log_path, env):
        calls.append(list(cmd))
        if any("run_experiments.py" in part for part in cmd):
            return 130
        return 0

    monkeypatch.setattr(run_colab, "_run_streaming", fake_streaming)
    rc = run_colab.main([
        "--drive_root", str(tmp_path / "drive"),
        "--output_root", str(tmp_path / "local_runs"),
        "--stage", "core",
        "--skip_data_sync",
        "--finalize",
    ])
    out = capsys.readouterr().out
    assert rc == 1
    assert "exit=130" in out
    assert not any("build_results.py" in part for cmd in calls for part in cmd)
    assert not any("pack_outputs.py" in part for cmd in calls for part in cmd)
