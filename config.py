"""Параметри методу та шляхи до каталогів."""
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")
# Модель, яку завантажує програма (результати наведено в п. 3.6 пояснювальної записки)
MODEL_FILE = "lcnn_20261122_231928.pt"


@dataclass
class FeatureConfig:
    sample_rate: int = 16000      # частота дискретизації, Гц
    segment_seconds: float = 2.0  # довжина фрагмента, що подається на мережу, с
    n_fft: int = 512              # розмір ШПФ
    win_length: int = 400         # вікно аналізу 25 мс
    hop_length: int = 160         # крок 10 мс
    pre_emphasis: float = 0.97    # коефіцієнт передспотворення
    trim_db: float = 40.0         # поріг обрізання тиші на краях, дБ
    n_filters: int = 70           # лінійних трикутних фільтрів
    n_ceps: int = 20              # кепстральних коефіцієнтів

    @property
    def segment_samples(self) -> int:
        return int(self.segment_seconds * self.sample_rate)

    @property
    def n_features(self) -> int:
        return 3 * self.n_ceps    # LFCC + Δ + ΔΔ

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
