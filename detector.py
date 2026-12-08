 
import numpy as np
import torch

from audio_features import extract_features, preprocess, resample, split_segments
from config import MODEL_FILE, MODELS_DIR, FeatureConfig
from models import LCNN


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=np.float64)))


class Detector:
    def __init__(self, model, cfg, threshold=0.0, metrics=None):
        self.model, self.cfg = model.eval(), cfg
        self.threshold, self.metrics = float(threshold), metrics or {}

    @classmethod
    def load(cls, path):
        meta = torch.load(path, map_location="cpu", weights_only=True)
        cfg = FeatureConfig.from_dict(meta["feature_config"])
        model = LCNN(cfg.n_features)
        model.load_state_dict(meta["state_dict"])
        return cls(model, cfg, meta["threshold"], meta.get("metrics"))

    def save(self, path):
        torch.save({"model_type": "lcnn", "feature_config": self.cfg.to_dict(), "threshold": self.threshold,
                    "metrics": self.metrics, "state_dict": self.model.state_dict()}, path)

    def scores(self, y):
        """Логіти фрагментів уже обробленого сигналу та початки фрагментів (у відліках)."""
        starts, segments = split_segments(y, self.cfg.segment_samples)
        x = torch.from_numpy(np.stack([extract_features(s, self.cfg) for s in segments])).unsqueeze(1)
        with torch.no_grad():
            return self.model(x).numpy(), np.array(starts)

    def analyze(self, y, sr):
        y = preprocess(resample(y, sr, self.cfg.sample_rate), self.cfg)
        logits, starts = self.scores(y)
        score = float(logits.mean())
        return {"probability": float(sigmoid(score - self.threshold)), "is_fake": score >= self.threshold,
                "duration": len(y) / self.cfg.sample_rate, "starts": starts / self.cfg.sample_rate,
                "segment_probs": sigmoid(logits - self.threshold)}


def default_model():
    """Модель із config.MODEL_FILE; якщо її немає – остання за міткою часу в назві файлу."""
    path = MODELS_DIR / MODEL_FILE
    if path.exists():
        return path
    files = sorted(MODELS_DIR.glob("lcnn_*.pt"))
    return files[-1] if files else None
