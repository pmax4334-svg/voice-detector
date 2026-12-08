"""
Модульні тести UT-01 – UT-10 (табл. 3.2 пояснювальної записки).

Запуск:  python test_units.py
Набір даних не потрібен; результат кожного тесту виводиться в консоль.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from audio_features import extract_features, fix_length, linear_filterbank, preprocess, split_segments
from config import FeatureConfig
from detector import Detector
from models import LCNN, MaxFeatureMap
from train import compute_eer

CFG = FeatureConfig(segment_seconds=2.0)
SR = CFG.sample_rate
RESULTS = []


def check(tid, name, actual, ok):
    RESULTS.append(bool(ok))
    print(f"{tid} {'ПРОЙДЕНО' if ok else 'НЕ ПРОЙДЕНО'}: {name} | {actual}")


def ut01():
    t = np.arange(SR) / SR
    y = np.concatenate([np.zeros(SR // 2), 0.3 * np.sin(2 * np.pi * 440 * t), np.zeros(SR // 2)]).astype(np.float32)
    p = preprocess(y, CFG)
    check("UT-01", "Обрізання тиші: 0,5 с тиші + 1 с тону 440 Гц + 0,5 с тиші",
          f"тривалість {len(p) / SR:.3f} с, пік {np.abs(p).max():.3f}",
          abs(len(p) / SR - 1.0) < 0.06 and abs(np.abs(p).max() - 0.95) < 1e-3)


def ut02():
    short = np.random.default_rng(0).standard_normal(SR // 2).astype(np.float32)
    longer = np.random.default_rng(1).standard_normal(3 * SR).astype(np.float32)
    a, b = fix_length(short, 2 * SR), fix_length(longer, 2 * SR)
    centre = np.array_equal(b, longer[SR // 2: SR // 2 + 2 * SR])
    check("UT-02", "Приведення до 2 с записів 0,5 с і 3 с", f"{len(a)} і {len(b)} відліків, центр збережено: {centre}",
          len(a) == len(b) == 2 * SR and centre)


def ut03():
    starts, segs = split_segments(np.zeros(7 * SR, np.float32), 2 * SR)
    _, segs2 = split_segments(np.zeros(int(1.5 * SR), np.float32), 2 * SR)
    sec = [s / SR for s in starts]
    check("UT-03", "Поділ записів 7 с і 1,5 с на фрагменти 2 с",
          f"7 с: {len(segs)} фрагм., початки {sec}; 1,5 с: {len(segs2)} фрагм.",
          len(segs) == 6 and sec == [0, 1, 2, 3, 4, 5] and len(segs2) == 1)


def ut04():
    fb = linear_filterbank(CFG)
    centers = fb.argmax(axis=1) * SR / CFG.n_fft
    check("UT-04", "Банк лінійних трикутних фільтрів",
          f"форма {fb.shape}, центри від {centers[0]:.0f} до {centers[-1]:.0f} Гц", fb.shape == (70, 257))


def ut05():
    x = np.random.default_rng(2).standard_normal(2 * SR).astype(np.float32) * 0.1
    f = extract_features(x, CFG)
    check("UT-05", "Ознаки LFCC + Δ + ΔΔ для фрагмента 2 с",
          f"форма {f.shape}, max|середнє| {np.abs(f.mean(axis=1)).max():.1e}, "
          f"СКВ {f.std(axis=1).min():.3f}–{f.std(axis=1).max():.3f}",
          f.shape == (60, 198) and np.abs(f.mean(axis=1)).max() < 1e-3)


def ut06():
    eer, _ = compute_eer(np.array([0, 0, 0, 0, 1, 1, 1, 1]), np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9]))
    check("UT-06", "EER на контрольних оцінках 4 + 4 з однією помилкою в кожному класі",
          f"EER = {eer * 100:.1f} %", abs(eer - 0.25) < 1e-9)


def ut07():
    out = MaxFeatureMap()(torch.tensor([[[[1.0]], [[5.0]], [[3.0]], [[2.0]]]])).flatten().tolist()
    check("UT-07", "Max-Feature-Map для 4 карт зі значеннями 1, 5, 3, 2", f"{out}", out == [3.0, 5.0])


def ut08():
    model = LCNN(60).eval()
    with torch.no_grad():
        o = model(torch.zeros(3, 1, 60, 198))
    n = sum(p.numel() for p in model.parameters())
    check("UT-08", "Пряме поширення LCNN для пакета 3 × 1 × 60 × 198", f"вихід {tuple(o.shape)}, параметрів {n}",
          tuple(o.shape) == (3,) and n == 189137)


def ut09_ut10():
    tmp = Path(tempfile.mkdtemp())
    try:
        det = Detector(LCNN(60), CFG, 0.5, {"test": {"eer": 0.1}})
        det.save(tmp / "m.pt")
        det2 = Detector.load(tmp / "m.pt")
        x = torch.randn(2, 1, 60, 198)
        with torch.no_grad():
            same = torch.allclose(det.model(x), det2.model(x))
        check("UT-09", "Збереження й завантаження моделі",
              f"виходи збігаються: {same}, поріг {det2.threshold}, показники {det2.metrics}",
              same and det2.threshold == 0.5 and det2.metrics == {"test": {"eer": 0.1}})
        r = det2.analyze(np.zeros(2 * SR, np.float32), SR)
        check("UT-10", "Аналіз запису з повної тиші",
              f"ймовірність {r['probability']:.3f}, фрагментів {len(r['segment_probs'])}",
              0 <= r["probability"] <= 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    for test in (ut01, ut02, ut03, ut04, ut05, ut06, ut07, ut08, ut09_ut10):
        test()
    print(f"\nПройдено {sum(RESULTS)} із {len(RESULTS)}")
    sys.exit(0 if all(RESULTS) else 1)
