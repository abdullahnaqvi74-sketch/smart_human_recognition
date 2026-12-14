import pytest

from shr.activity.classifier import ActivityClassifier
from shr.activity.dataset import iter_windows, load_recordings
from shr.activity.smoothing import LabelSmoother
from shr.activity.synthetic import make_synthetic_recordings
from shr.activity.train import train_activity_model


def test_train_on_synthetic_data_and_predict(tmp_path):
    make_synthetic_recordings(tmp_path / "data", participants=4, clips_per_class=1, seed=1)
    out = tmp_path / "model.joblib"
    summary = train_activity_model(tmp_path / "data", out, reports_dir=tmp_path / "reports")
    assert out.exists()
    assert summary["split_by"] == "participant"
    assert set(summary["test_groups"]).isdisjoint(set(summary["participants"]) - set(summary["test_groups"]))
    assert summary["results"][summary["best_model"]]["macro_f1"] > 0.7
    assert (tmp_path / "reports" / "activity_report.json").exists()

    clf = ActivityClassifier.load(out)
    rec = load_recordings(tmp_path / "data")[0]
    lms, times = next(iter_windows(rec, clf.window_size, clf.stride, clf.sample_rate_hz))
    label, conf = clf.predict(lms, times)
    assert label in clf.classes and 0 <= conf <= 1


def test_lstm_chooses_epoch_on_validation_not_test(tmp_path):
    pytest.importorskip("torch")
    from shr.activity.lstm import train_lstm

    make_synthetic_recordings(tmp_path / "data", participants=5, clips_per_class=1, seed=2)
    out = tmp_path / "model.pt"
    summary = train_lstm(tmp_path / "data", out, epochs=2, hidden=8, layers=1)
    assert out.exists()
    fit, val, test = set(summary["fit_groups"]), set(summary["val_groups"]), set(summary["test_groups"])
    assert fit and val and test
    assert fit.isdisjoint(val) and fit.isdisjoint(test) and val.isdisjoint(test)
    assert "val_macro_f1" in summary["metrics"] and "val_macro_f1" in summary["history"][0]
    assert "test_macro_f1" not in summary["history"][0]


def test_label_smoother():
    sm = LabelSmoother(k=5, min_confidence=0.5)
    assert sm.update("walking", 0.9)[0] == "walking"
    assert sm.update("standing", 0.9)[0] == "standing"   # tie -> most recent
    assert sm.update("walking", 0.9)[0] == "walking"
    assert sm.update("running", 0.2)[0] == "walking"     # low confidence counts as uncertain
