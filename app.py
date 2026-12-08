 
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from audio_features import load_audio, log_spectrogram_db, preprocess
from config import AUDIO_EXT
from detector import Detector, default_model

try:
    import sounddevice as sd
except Exception:   
    sd = None

SR = 16000
FAKE_COLOR, REAL_COLOR, GRAY = "#c62828", "#2e7d32", "#555555"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Виявлення штучно синтезованого голосу")
        self.geometry("1200x780")
        path = default_model()
        self.detector = Detector.load(path) if path else None

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Відкрити аудіофайл…", command=self.open_file).pack(side="left")
        ttk.Button(top, text="Записати з мікрофона", command=self.record).pack(side="left", padx=(12, 4))
        self.seconds = tk.IntVar(value=5)
        ttk.Spinbox(top, from_=2, to=30, width=4, textvariable=self.seconds).pack(side="left")
        ttk.Label(top, text="с").pack(side="left")
        if self.detector:
            info = f"Модель: {path.name}"
            test = self.detector.metrics.get("test", {})
            if "eer" in test:
                info += f"   |   EER на тесті: {test['eer'] * 100:.2f} %"
        else:
            info = "Немає навченої моделі – спершу запустіть train.py"
        ttk.Label(top, text=info, foreground="#1a237e").pack(side="right")

        left = ttk.Frame(self, padding=(14, 6))
        left.pack(side="left", fill="y")
        self.verdict = tk.Label(left, text="—", font=("Segoe UI", 20, "bold"), fg=GRAY, wraplength=280,
                                justify="left")
        self.verdict.pack(anchor="w", pady=(20, 10))
        self.details = ttk.Label(left, text="Відкрийте аудіофайл\nабо запишіть голос.", font=("Segoe UI", 11),
                                 justify="left")
        self.details.pack(anchor="w")

        self.fig = Figure(figsize=(8.5, 6.5))
        self.axes = self.fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1.5, 1]})
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Аудіо", " ".join("*" + e for e in AUDIO_EXT))])
        if path:
            try:
                self.analyze(load_audio(path, SR), Path(path).name)
            except Exception as e:
                messagebox.showerror("Помилка", f"Не вдалося обробити файл:\n{e}")

    def record(self):
        if sd is None:
            messagebox.showerror("Помилка", "Не встановлено пакет sounddevice")
            return
        self.verdict.config(text="Йде запис…", fg=GRAY)
        self.update()
        y = sd.rec(int(self.seconds.get()) * SR, samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        self.analyze(y[:, 0], "Запис з мікрофона")

    def analyze(self, y, name):
        if self.detector is None:
            messagebox.showwarning("Немає моделі", "Спершу навчіть модель: python train.py --data …")
            return
        r = self.detector.analyze(y, SR)
        self.verdict.config(text="СИНТЕЗОВАНИЙ ГОЛОС" if r["is_fake"] else "СПРАВЖНІЙ ГОЛОС",
                            fg=FAKE_COLOR if r["is_fake"] else REAL_COLOR)
        self.details.config(text=f"{name}\n\nЙмовірність синтезу: {r['probability'] * 100:.1f} %\n"
                                 f"Тривалість мовлення: {r['duration']:.2f} с\n"
                                 f"Фрагментів: {len(r['segment_probs'])}")
        self.plot(preprocess(y, self.detector.cfg), r)

    def plot(self, y, r):
        cfg, (ax1, ax2, ax3) = self.detector.cfg, self.axes
        for ax in self.axes:
            ax.clear()
        duration = len(y) / SR
        step = max(1, len(y) // 20000)
        ax1.plot(np.arange(0, len(y), step) / SR, y[::step], lw=0.6, color="#1565c0")
        ax1.set_title("Осцилограма", fontsize=10)
        spec = log_spectrogram_db(y, cfg)
        ax2.imshow(spec, origin="lower", aspect="auto", cmap="magma", vmin=spec.max() - 80,
                   extent=[0, duration, 0, SR / 2000])
        ax2.set(title="Спектрограма", ylabel="Частота, кГц")
        centers = r["starts"] + min(cfg.segment_seconds, duration) / 2
        probs = r["segment_probs"] * 100
        ax3.plot(centers, probs, "-", color="gray")
        ax3.scatter(centers, probs, c=[FAKE_COLOR if p >= 50 else REAL_COLOR for p in probs], zorder=3)
        ax3.axhline(50, ls="--", color="black", lw=1)
        ax3.set(title=f"Ймовірність синтезу по фрагментах ({cfg.segment_seconds:g} с)", ylabel="%",
                xlabel="Час, с", ylim=(-4, 104), xlim=(0, max(duration, 1e-3)))
        self.fig.tight_layout()
        self.canvas.draw_idle()


if __name__ == "__main__":
    try:  # чіткі шрифти при масштабуванні Windows
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()
