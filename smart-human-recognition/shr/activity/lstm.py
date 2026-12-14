"""Optional LSTM activity model.

Use this only if Random Forest / SVM are not good enough (design: "LSTM only if needed").
An LSTM reads the window frame by frame, so it can learn movement patterns
that summary statistics miss. It needs more data and a GPU helps (use Colab).

PyTorch is installed together with Ultralytics.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from shr.activity.dataset import build_window_dataset, load_recordings
from shr.activity.train import choose_split
from shr.pose.features import FEATURE_VERSION, sequence_features

log = logging.getLogger(__name__)


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch is needed for the LSTM model. Install it from https://pytorch.org") from exc
    return torch


def build_model(input_size: int, n_classes: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
    torch = _torch()
    nn = torch.nn

    class ActivityLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden, num_layers=layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1])

    return ActivityLSTM()


def train_lstm(data_dir: str | Path, out_path: str | Path, *, window_size: int = 20, stride: int = 5,
               sample_rate_hz: float = 10.0, min_visibility: float = 0.5, max_missing_ratio: float = 0.3,
               epochs: int = 40, batch_size: int = 64, lr: float = 1e-3, hidden: int = 64, layers: int = 2,
               test_size: float = 0.25, val_size: float = 0.2, seed: int = 42,
               device: str | None = None) -> dict:
    torch = _torch()
    from sklearn.metrics import accuracy_score, f1_score

    recordings = load_recordings(data_dir)
    if not recordings:
        raise FileNotFoundError(f"No recordings found in {data_dir}")
    ds = build_window_dataset(recordings, window_size, stride, sample_rate_hz, min_visibility, max_missing_ratio,
                              sequences=True)
    if len(ds.X) < 20:
        raise ValueError(f"Only {len(ds.X)} usable windows; an LSTM needs much more data.")
    labels = sorted(set(ds.y.tolist()))
    y_idx = np.array([labels.index(v) for v in ds.y])
    groups = ds.groups if len(set(ds.groups.tolist())) > 1 else ds.recording_ids.astype(str)
    tr, te = choose_split(ds.y, groups, test_size, seed)

    # The best epoch is chosen on a VALIDATION split taken from the training people only.
    # Choosing it on the test set would make the reported test score too optimistic.
    tr_groups = groups[tr] if len(set(groups[tr].tolist())) > 1 else ds.recording_ids[tr].astype(str)
    if len(set(tr_groups.tolist())) < 2:
        raise ValueError("Not enough participants or recordings to hold out a validation split. Collect more data.")
    fit_rel, val_rel = choose_split(ds.y[tr], tr_groups, val_size, seed + 1000)
    fit, val = tr[fit_rel], tr[val_rel]

    n_feat = ds.X.shape[2]
    mean = ds.X[fit].reshape(-1, n_feat).mean(axis=0)
    std = ds.X[fit].reshape(-1, n_feat).std(axis=0) + 1e-6
    Xn = ((ds.X - mean) / std).astype(np.float32)

    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(n_feat, len(labels), hidden, layers).to(device)
    counts = np.bincount(y_idx[fit], minlength=len(labels)).astype(np.float32)
    weights = torch.tensor(len(fit) / (len(labels) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_ds = torch.utils.data.TensorDataset(torch.from_numpy(Xn[fit]), torch.from_numpy(y_idx[fit]))
    loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    x_val = torch.from_numpy(Xn[val]).to(device)
    x_test = torch.from_numpy(Xn[te]).to(device)

    best_f1, best_state, history = -1.0, None, []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            pred = model(x_val).argmax(dim=1).cpu().numpy()
        f1 = float(f1_score(y_idx[val], pred, average="macro", zero_division=0))
        history.append({"epoch": epoch + 1, "loss": total / len(fit), "val_macro_f1": f1})
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log.info("epoch %d loss %.4f validation macro F1 %.3f", epoch + 1, total / len(fit), f1)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():  # the test set is used once, after the epoch has been chosen
        pred = model(x_test).argmax(dim=1).cpu().numpy()
    metrics = {"accuracy": float(accuracy_score(y_idx[te], pred)),
               "macro_f1": float(f1_score(y_idx[te], pred, average="macro", zero_division=0)),
               "val_macro_f1": best_f1}
    ckpt = {
        "state_dict": best_state, "classes": labels, "input_size": int(n_feat), "hidden": hidden, "layers": layers,
        "mean": mean.astype(float).tolist(), "std": std.astype(float).tolist(), "window_size": window_size,
        "stride": stride, "sample_rate_hz": sample_rate_hz, "min_visibility": min_visibility,
        "max_missing_ratio": max_missing_ratio, "feature_version": FEATURE_VERSION,
        "trained_at": datetime.now().isoformat(timespec="seconds"), "metrics": metrics,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    return {"metrics": metrics, "labels": labels, "n_windows": int(len(ds.X)), "history": history,
            "out_path": str(out_path),
            "fit_groups": sorted(set(tr_groups[fit_rel].tolist())),
            "val_groups": sorted(set(tr_groups[val_rel].tolist())),
            "test_groups": sorted(set(groups[te].tolist()))}


class LSTMActivityClassifier:
    kind = "lstm"

    def __init__(self, ckpt: dict, model, torch) -> None:
        self._torch = torch
        self.model = model
        self.classes = list(ckpt["classes"])
        self.mean = np.asarray(ckpt["mean"], dtype=np.float32)
        self.std = np.asarray(ckpt["std"], dtype=np.float32)
        self.window_size = int(ckpt["window_size"])
        self.stride = int(ckpt.get("stride", 5))
        self.sample_rate_hz = float(ckpt["sample_rate_hz"])
        self.min_visibility = float(ckpt.get("min_visibility", 0.5))
        self.max_missing_ratio = float(ckpt.get("max_missing_ratio", 0.3))
        self.name = "lstm"

    @classmethod
    def load(cls, path: str | Path) -> LSTMActivityClassifier:
        torch = _torch()
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        model = build_model(ckpt["input_size"], len(ckpt["classes"]), ckpt["hidden"], ckpt["layers"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return cls(ckpt, model, torch)

    def predict(self, lms: Sequence[np.ndarray | None], times: Sequence[float]) -> tuple[str, float] | None:
        seq = sequence_features(lms, times, self.min_visibility, self.max_missing_ratio)
        if seq is None or seq.shape[0] != self.window_size:
            return None
        x = ((seq - self.mean) / self.std).astype(np.float32)
        with self._torch.no_grad():
            logits = self.model(self._torch.from_numpy(x[None]))
            proba = self._torch.softmax(logits, dim=1)[0].numpy()
        i = int(np.argmax(proba))
        return self.classes[i], float(proba[i])
