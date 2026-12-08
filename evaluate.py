"""
Оцінювання навченої моделі на валідаційній і тестовій частинах FoR for-2sec.

Відтворює таблиці п. 3.6 пояснювальної записки:
  табл. 3.5 – EER, точність, влучність, повнота, F1 і AUC на записах без спотворень;
  табл. 3.7 – ті самі показники для записів, обмежених смугою до 4 кГц і з білим шумом 20 дБ.

Спотворення використано лише як діагностичний експеримент для перевірки причини помилок
на тестовій вибірці (п. 3.6.3). До методу вони не входять і в програмі app.py не застосовуються.

Запуск:
  python evaluate.py --data <тека for-2seconds> [--model models/lcnn_20261122_231928.pt]
Результати: reports/eval_<назва моделі>/eval.json та eval_scores.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from audio_features import load_audio, preprocess, resample
from config import AUDIO_EXT, REPORTS_DIR
from detector import Detector, default_model
from train import quality_metrics

SPLIT_DIRS = {"val": "validation", "test": "testing"}
CONDITIONS = ("original", "band4k", "noise20db")
TITLES = {"original": "без спотворень", "band4k": "смуга до 4 кГц", "noise20db": "шум 20 дБ"}


def files_of(root, split, cls):
    d = Path(root) / SPLIT_DIRS[split] / cls
    return sorted(p for p in d.glob("*") if p.suffix.lower() in AUDIO_EXT)


def distort(y, condition, rng, sr=16000):
    if condition == "band4k":       # передискретизація 16 → 8 → 16 кГц прибирає все вище 4 кГц
        return resample(resample(y, sr, 8000), 8000, sr)
    if condition == "noise20db":    # білий шум з відношенням сигнал/шум 20 дБ
        power = float(np.mean(y ** 2)) + 1e-12
        return (y + rng.standard_normal(len(y)).astype(np.float32) * np.sqrt(power / 100)).astype(np.float32)
    return y


def main():
    p = argparse.ArgumentParser(description="Оцінювання моделі на FoR for-2sec (табл. 3.5 і 3.7)")
    p.add_argument("--data", required=True, help="тека for-2seconds з підтеками validation і testing")
    p.add_argument("--model", default=None, help="файл моделі (типово – config.MODEL_FILE)")
    args = p.parse_args()

    path = Path(args.model) if args.model else default_model()
    det = Detector.load(path)
    cfg = det.cfg
    print(f"Модель {path.name}, поріг {det.threshold:.4f}")
    rng = np.random.default_rng(7)  # фіксований шум – результати повторювані

    rows = []
    for split in SPLIT_DIRS:
        items = [(f, 0) for f in files_of(args.data, split, "real")] + \
                [(f, 1) for f in files_of(args.data, split, "fake")]
        for i, (f, label) in enumerate(items, 1):
            y = load_audio(f, cfg.sample_rate)
            row = {"split": split, "label": label, "file": f.name}
            for c in CONDITIONS:
                z = distort(y, c, rng, cfg.sample_rate)
                row[c] = float(det.scores(preprocess(z, cfg))[0].mean())
            rows.append(row)
            if i % 500 == 0:
                print(f"  {split}: {i}/{len(items)}")

    out = REPORTS_DIR / f"eval_{path.stem}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "eval_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "label", "file", *CONDITIONS])
        w.writeheader()
        w.writerows(rows)

    result = {"model": path.name, "threshold": det.threshold}
    print(f"\n{'Вибірка':12s}{'Умови':18s}{'EER, %':>8s}{'Точн., %':>10s}{'Влучн.':>8s}"
          f"{'Повнота':>9s}{'F1':>7s}{'AUC':>7s}")
    for split in SPLIT_DIRS:
        sub = [r for r in rows if r["split"] == split]
        for c in CONDITIONS:
            m = quality_metrics([r["label"] for r in sub], [r[c] for r in sub], det.threshold)
            result[f"{split}/{c}"] = m
            print(f"{split:12s}{TITLES[c]:18s}{m['eer'] * 100:8.2f}{m['accuracy'] * 100:10.2f}"
                  f"{m['precision']:8.3f}{m['recall']:9.3f}{m['f1']:7.3f}{m['auc']:7.3f}")
    (out / "eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗвіт: {out}")


if __name__ == "__main__":
    main()
