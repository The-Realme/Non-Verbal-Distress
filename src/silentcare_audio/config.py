"""Central configuration for the audio pipeline."""
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELS = ("achievement", "anger", "fear", "pain", "pleasure", "surprise")
INTENSITIES = ("low", "moderate", "strong", "peak")
LABEL_TO_INDEX = {name: i for i, name in enumerate(LABELS)}

@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    duration_seconds: float = 2.0
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 64
    fmin: float = 50.0
    fmax: float = 8000.0
    power: float = 2.0
    db_reference: float = 1.0
    center: bool = True

    @property
    def samples(self) -> int:
        return round(self.sample_rate * self.duration_seconds)

    @property
    def time_frames(self) -> int:
        return 1 + self.samples // self.hop_length

    def to_dict(self) -> dict:
        return asdict(self) | {"samples": self.samples, "time_frames": self.time_frames}

FEATURES = FeatureConfig()
RAW_VIVAE_DIR = PROJECT_ROOT / "data" / "raw" / "VIVAE"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = PROCESSED_DIR / "logmel"
