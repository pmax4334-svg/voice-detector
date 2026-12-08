"""
Середні енергетичні спектри справжніх і синтезованих записів FoR for-2sec.

Будує рисунки пояснювальної записки:
  рис. 1.3 – навчальна частина, 1000 + 1000 випадково вибраних записів;
  рис. 3.5 – навчальна (ті самі записи) і тестова (усі записи) частини.
Обробка така сама, як у методі: 16 кГц, обрізання тиші, нормалізація, вікно 25 мс, ШПФ 512.

Запуск:
  python spectra.py --data <тека for-2seconds> [--n 1000]
Результати: reports/spectra/ (spectra.npz, fig_1_3_mean_spectrum.png, fig_3_5_spectra.png,
            bands.txt – різниці рівнів у смугах і кількість записів, що походять з MP3)
"""
import argparse
import random
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from audio_features import load_audio, power_spectrogram, preprocess
from config import AUDIO_EXT, REPORTS_DIR, FeatureConfig

SPLIT_DIRS = {"train": "training", "test": "testing"}
CM = 1 / 2.54


def mean_spectrum_db(files, cfg):
    acc = [10 * np.log10(power_spectrogram(preprocess(load_audio(f, cfg.sample_rate), cfg), cfg).mean(axis=1)
                         + 1e-10) for f in files]
    return np.mean(acc, axis=0)


def main():
    p = argparse.ArgumentParser(description="Середні спектри класів FoR for-2sec (рис. 1.3 і 3.5)")
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=1000, help="записів кожного класу з навчальної частини")
    args = p.parse_args()

    cfg = FeatureConfig()
    rng = random.Random(42)
    freq_khz = np.fft.rfftfreq(cfg.n_fft, 1 / cfg.sample_rate) / 1000
    sp = {}
    for split, n in (("train", args.n), ("test", None)):
        for cls in ("real", "fake"):
            d = Path(args.data) / SPLIT_DIRS[split] / cls
            files = sorted(f for f in d.glob("*") if f.suffix.lower() in AUDIO_EXT)
            if n:
                files = rng.sample(files, min(n, len(files)))
            sp[f"{split}_{cls}"] = mean_spectrum_db(files, cfg)
            print(f"{split}/{cls}: {len(files)} записів")

    out = REPORTS_DIR / "spectra"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "spectra.npz", freq_khz=freq_khz, **sp)

    lines = []
    for split in SPLIT_DIRS:
        for lo, hi in ((0, 4), (4, 6), (6, 7), (7, 8)):
            m = (freq_khz >= lo) & (freq_khz < hi)
            diff = sp[f"{split}_fake"][m].mean() - sp[f"{split}_real"][m].mean()
            lines.append(f"{split}: {lo}-{hi} кГц, синтезовані мінус справжні {diff:+.1f} дБ")
    # походження записів: у назвах файлів FoR зберігається вихідний формат (напр. file123.mp3.wav_16k...)
    for part in ("training", "validation", "testing"):
        for cls in ("real", "fake"):
            names = [f.name.lower() for f in (Path(args.data) / part / cls).glob("*") if f.suffix.lower() in AUDIO_EXT]
            n_mp3 = sum(".mp3" in n for n in names)
            lines.append(f"{part}/{cls}: {n_mp3} із {len(names)} записів мають походження MP3")
    (out / "bands.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig = Figure(figsize=(16 * CM, 6.3 * CM))
    ax = fig.subplots()
    ax.plot(freq_khz, sp["train_real"], color="black", lw=1.4, label=f"справжнє мовлення ({args.n} записів)")
    ax.plot(freq_khz, sp["train_fake"], color="black", lw=1.4, ls="--",
            label=f"синтезоване мовлення ({args.n} записів)")
    ax.set(xlim=(0, 8), xlabel="Частота, кГц", ylabel="Середній рівень, дБ")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_1_3_mean_spectrum.png", dpi=300)

    fig = Figure(figsize=(16.5 * CM, 6.0 * CM))
    a1, a2 = fig.subplots(1, 2, sharey=True)
    for ax, split, title in ((a1, "train", "Навчальна вибірка"), (a2, "test", "Тестова вибірка")):
        ax.plot(freq_khz, sp[f"{split}_real"], color="black", lw=1.2, label="справжні")
        ax.plot(freq_khz, sp[f"{split}_fake"], color="black", lw=1.1, ls="--", label="синтезовані")
        ax.set(xlim=(0, 8), xlabel="Частота, кГц", title=title)
        ax.grid(alpha=0.3)
    a1.set_ylabel("Середній рівень, дБ")
    a1.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "fig_3_5_spectra.png", dpi=300)
    print(f"Рисунки: {out}")


if __name__ == "__main__":
    main()
