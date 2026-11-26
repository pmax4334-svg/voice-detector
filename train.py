 
import argparse
import copy
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from matplotlib.figure import Figure
from torch.utils.data import DataLoader, Dataset

from audio_features import extract_features, fix_length, load_audio, preprocess
from config import AUDIO_EXT, MODELS_DIR, REPORTS_DIR, FeatureConfig
from detector import Detector
from models import LCNN

SPLITS = {"train": ("train", "training"), "val": ("val", "validation"), "test": ("test", "testing")}


def load_splits(root, limit, seed):
    rng = random.Random(seed)
    splits = {}
    for name, aliases in SPLITS.items():
        folder = next((root / a for a in aliases if (root / a).is_dir()), None)
        if folder is None:
            raise SystemExit(f"У {root} немає підтеки {aliases[0]}/")
        by_class = [[(str(f), label) for f in sorted((folder / cls).rglob("*")) if f.suffix.lower() in AUDIO_EXT]
                    for label, cls in enumerate(("real", "fake"))]
        if limit and name != "test":  # тест завжди повний
            n = limit if name == "train" else max(1, limit // 4)
            by_class = [rng.sample(items, min(n, len(items))) for items in by_class]
        splits[name] = by_class[0] + by_class[1]
        rng.shuffle(splits[name])
    return splits


class Fragments(Dataset):
     

    def __init__(self, items, cfg, train):
        self.items, self.cfg = items, cfg
        self.rng = np.random.default_rng(42) if train else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        y = preprocess(load_audio(path, self.cfg.sample_rate), self.cfg)
        y = fix_length(y, self.cfg.segment_samples, self.rng)
        return torch.from_numpy(extract_features(y, self.cfg)).unsqueeze(0), torch.tensor(label, dtype=torch.float32)


def compute_eer(labels, scores):
     
    order = np.argsort(scores)
    s, l = np.asarray(scores)[order], np.asarray(labels)[order]
    fnr = np.concatenate([[0], np.cumsum(l)])[:-1] / l.sum()
    fpr = 1 - np.concatenate([[0], np.cumsum(1 - l)])[:-1] / (1 - l).sum()
    i = int(np.argmin(np.abs(fnr - fpr)))
    return float((fnr[i] + fpr[i]) / 2), float(s[i])


def validate(model, loader):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            scores.append(model(x).numpy())
            labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels).astype(int)


def main():
    p = argparse.ArgumentParser(description="Навчання LCNN для виявлення синтезованого голосу")
    p.add_argument("--data", required=True)
    p.add_argument("--seconds", type=float, default=4.0, help="довжина фрагмента, с")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=5, help="рання зупинка: епох без покращення EER")
    p.add_argument("--limit", type=int, default=0, help="не більше N файлів кожного класу (0 – усі)")
    args = p.parse_args()

    torch.manual_seed(42)
    cfg = FeatureConfig(segment_seconds=args.seconds)
    splits = load_splits(Path(args.data), args.limit, 42)
    for name, items in splits.items():
        print(f"{name}: {len(items)} файлів, з них синтезованих {sum(l for _, l in items)}")

    train_dl = DataLoader(Fragments(splits["train"], cfg, True), batch_size=32, shuffle=True, drop_last=True)
    val_dl = DataLoader(Fragments(splits["val"], cfg, False), batch_size=32)
    model = LCNN(cfg.n_features)
    n_fake = sum(l for _, l in splits["train"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(splits["train"]) - n_fake) / max(n_fake, 1)))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best, history, bad = None, [], 0
    for epoch in range(1, args.epochs + 1):
        t0, losses = time.time(), []
        model.train()
        for x, y in train_dl:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scores, labels = validate(model, val_dl)
        eer, threshold = compute_eer(labels, scores)
        history.append((float(np.mean(losses)), eer))
        print(f"Епоха {epoch:2d} | втрати {history[-1][0]:.4f} | EER на валідації {eer * 100:5.2f} % "
              f"| {time.time() - t0:4.0f} с")
        if best is None or eer < best["eer"]:
            best, bad = {"eer": eer, "threshold": threshold, "state": copy.deepcopy(model.state_dict())}, 0
        else:
            bad += 1
            if bad >= args.patience:
                print("Рання зупинка")
                break

    model.load_state_dict(best["state"])
    det = Detector(model, cfg, best["threshold"])
    test_labels = np.array([l for _, l in splits["test"]])
    test_scores = np.array([det.scores(preprocess(load_audio(f, cfg.sample_rate), cfg))[0].mean()
                            for f, _ in splits["test"]])
    test_eer, _ = compute_eer(test_labels, test_scores)
    accuracy = float(np.mean((test_scores >= det.threshold) == test_labels))
    det.metrics = {"val": {"eer": best["eer"]}, "test": {"eer": test_eer, "accuracy": accuracy}}
    print(f"ТЕСТ: EER {test_eer * 100:.2f} %, точність {accuracy * 100:.2f} %")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    MODELS_DIR.mkdir(exist_ok=True)
    det.save(MODELS_DIR / f"lcnn_{stamp}.pt")
    out = REPORTS_DIR / stamp
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(det.metrics, indent=2), encoding="utf-8")
    fig = Figure(figsize=(9, 3.5))
    ax1, ax2 = fig.subplots(1, 2)
    epochs = np.arange(1, len(history) + 1)
    ax1.plot(epochs, [h[0] for h in history], "o-")
    ax1.set(title="Функція втрат (навчання)", xlabel="Епоха")
    ax2.plot(epochs, [h[1] * 100 for h in history], "o-", color="tab:red")
    ax2.set(title="EER на валідації, %", xlabel="Епоха")
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    print(f"Модель: models/lcnn_{stamp}.pt, звіт: {out}")


if __name__ == "__main__":
    main()
