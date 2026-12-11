"""Strict VIVAE filename parsing and audio metadata audit."""
from __future__ import annotations
import re
import warnings
from pathlib import Path
import pandas as pd
import soundfile as sf
from .config import INTENSITIES, LABELS, PROCESSED_DIR, RAW_VIVAE_DIR

PATTERN = re.compile(r"^(?P<speaker_id>S\d{2})_(?P<label>[a-z]+)_(?P<intensity>[a-z]+)_(?P<recording_index>\d+)\.wav$", re.IGNORECASE)

def discover_full_set(raw_dir: Path = RAW_VIVAE_DIR) -> Path:
    """Locate the sole full_set beneath configured raw data; reject ambiguity."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"VIVAE raw folder not found: {raw_dir}. Place/extract VIVAE-1.zip there.")
    found = sorted(p for p in raw_dir.rglob("full_set") if p.is_dir())
    if not found:
        raise FileNotFoundError(f"No full_set under {raw_dir}; extract VIVAE-1.zip so VIVAE/full_set exists.")
    if len(found) != 1:
        raise RuntimeError("Multiple full_set folders found; refusing arbitrary choice:\n" + "\n".join(map(str, found)))
    print(f"Resolved VIVAE full_set: {found[0]}")
    return found[0]

def parse_filename(path: str | Path) -> dict:
    """Parse filename and validate original VIVAE label vocabularies."""
    name = Path(path).name
    match = PATTERN.fullmatch(name)
    if not match: raise ValueError(f"Invalid VIVAE filename: {name}")
    row = match.groupdict()
    row["speaker_id"] = row["speaker_id"].upper()
    row["label"] = row["label"].lower()
    row["intensity"] = row["intensity"].lower()
    row["recording_index"] = int(row["recording_index"])
    if row["label"] not in LABELS: raise ValueError(f"Unexpected label {row['label']!r} in {name}")
    if row["intensity"] not in INTENSITIES: raise ValueError(f"Unexpected intensity {row['intensity']!r} in {name}")
    return row

def build_metadata(full_set: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Parse WAV names and verify readable audio headers; return table and issues."""
    folder = Path(full_set) if full_set else discover_full_set()
    wavs = sorted(folder.glob("*.wav")); rows=[]; issues=[]
    for wav in wavs:
        try:
            fields = parse_filename(wav)
            info = sf.info(str(wav))
            if info.channels != 1: issues.append(f"Expected mono, got {info.channels} channels: {wav.name}")
            if info.samplerate != 44100: issues.append(f"Unexpected rate {info.samplerate}: {wav.name}")
            rows.append({"file_path":str(wav.resolve()), "filename":wav.name, **fields,
                         "duration_seconds":info.duration,"sample_rate":info.samplerate,"channels":info.channels})
        except Exception as exc:
            issues.append(f"{wav.name}: {exc}")
    if len(wavs) != 1085: warnings.warn(f"Expected 1,085 full_set WAVs; found {len(wavs)}", RuntimeWarning)
    columns=["file_path","filename","speaker_id","label","intensity","recording_index","duration_seconds","sample_rate","channels"]
    frame=pd.DataFrame(rows,columns=columns)
    if frame.file_path.duplicated().any(): issues.append("Duplicate paths found")
    return frame, issues

if __name__ == "__main__":
    frame, issues=build_metadata()
    out=PROCESSED_DIR / "metadata.csv"
    out.parent.mkdir(parents=True,exist_ok=True); frame.to_csv(out,index=False)
    print(f"Audited {len(frame)} recordings; saved {out}")
    print("Category counts:\n",frame.label.value_counts().sort_index())
    print("Intensity counts:\n",frame.intensity.value_counts().sort_index())
    print("Duration seconds:\n",frame.duration_seconds.describe())
    print(f"Audit issues: {len(issues)}")
    for issue in issues[:30]: print(" -",issue)
