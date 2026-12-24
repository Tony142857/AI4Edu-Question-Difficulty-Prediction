"""Offline acceptance tests for the classroom distribution."""
from pathlib import Path
import pandas as pd
import pytest
from data_pipeline import load_dataset_bundle

ROOT = Path(__file__).resolve().parents[1]

def test_custom_csv(tmp_path):
    example = pd.read_csv(ROOT / "data/sample.csv")
    path = tmp_path / "copy.csv"
    example.to_csv(path, index=False)
    meta, frames = load_dataset_bundle("sample", file_path=path)
    assert [len(frames[s]) for s in ["train", "val", "test"]] == [18, 6, 6]
    assert meta["num_classes"] == 3
    example.loc[0, "label"] = 2
    example.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Invalid label"):
        load_dataset_bundle("sample", file_path=path)

def test_packaged_inference():
    from app import _discover_models, DATASET_PLACEHOLDER
    from inference import Predictor
    cards = [c for c in _discover_models() if "saved_models" in str(c["_artifact_path"])]
    assert {"dtqdc", "qdiff"} <= {c["dataset"] for c in cards}
    for card in cards:
        predictor = Predictor.load(card["_artifact_path"],device="cpu")
        q, o, c = DATASET_PLACEHOLDER[card["dataset"]]
        results = predictor.predict_components([q,q], [o,o], [c,c])
        assert len(results) == 2
        assert 0 <= results[0]["score"] <= 1
        assert results[0]["score"] == pytest.approx(results[1]["score"],abs=1e-5)

