"""Reproducible stratified speaker-group splits and persisted assignments."""
from __future__ import annotations

from itertools import combinations
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .config import LABELS, PROCESSED_DIR

SPLIT_NAMES = ("train", "validation", "test")


def _dataset_signature(metadata: pd.DataFrame) -> str:
    records = sorted(
        f"{row.file_path}|{row.speaker_id}|{row.label}"
        for row in metadata[["file_path", "speaker_id", "label"]].itertuples(index=False)
    )
    return hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest()


def validate_split_boundaries(splits: dict[str, pd.DataFrame], labels=LABELS) -> dict:
    """Assert file and speaker disjointness; print class coverage for each split."""
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError(f"Expected split names {SPLIT_NAMES}, received {sorted(splits)}")
    speaker_sets = {name: set(frame.speaker_id.astype(str)) for name, frame in splits.items()}
    for left, right in combinations(SPLIT_NAMES, 2):
        overlap = speaker_sets[left] & speaker_sets[right]
        if overlap:
            raise AssertionError(f"Speaker leakage between {left} and {right}: {sorted(overlap)}")
        print(f"Speaker boundary {left}/{right}: PASS (no overlap)")
    file_sets = {name: set(frame.file_path.astype(str)) for name, frame in splits.items()}
    for left, right in combinations(SPLIT_NAMES, 2):
        if file_sets[left] & file_sets[right]:
            raise AssertionError(f"Recording leakage between {left} and {right}")

    coverage = {}
    for name in SPLIT_NAMES:
        frame = splits[name]
        counts = frame.label.value_counts().reindex(labels, fill_value=0)
        missing = list(counts[counts == 0].index)
        print(f"{name}: speakers={sorted(speaker_sets[name])}; recordings={len(frame)}")
        print(counts.to_string())
        if missing:
            warnings.warn(f"{name} split is missing classes: {missing}", RuntimeWarning)
        coverage[name] = {label: int(counts[label]) for label in labels}
    return {"speakers": {k: sorted(v) for k, v in speaker_sets.items()}, "class_counts": coverage}


def speaker_group_splits(
    metadata: pd.DataFrame,
    n_test_speakers: int = 2,
    n_validation_speakers: int = 2,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Find a deterministic, class-balanced holdout by assigning whole speakers.

    All possible disjoint test/validation speaker groups are scored against the
    per-class proportions expected from their group sizes. The seeded speaker
    order makes equal-score assignments reproducible. This is practical for the
    dataset's 11 speakers and avoids row-level leakage entirely.
    """
    required = {"file_path", "speaker_id", "label"}
    missing_columns = required - set(metadata.columns)
    if missing_columns:
        raise ValueError(f"Metadata is missing required split columns: {sorted(missing_columns)}")
    if metadata.file_path.duplicated().any():
        raise ValueError("Metadata contains duplicate file_path values")
    speakers = sorted(metadata.speaker_id.astype(str).unique())
    n_speakers = len(speakers)
    n_train_speakers = n_speakers - n_test_speakers - n_validation_speakers
    if n_train_speakers < 1 or n_test_speakers < 1 or n_validation_speakers < 1:
        raise ValueError("Speaker allocation must leave at least one speaker in each split")

    rng = np.random.default_rng(seed)
    seeded_speakers = list(rng.permutation(speakers))
    speaker_counts = (
        metadata.assign(speaker_id=metadata.speaker_id.astype(str))
        .pivot_table(index="speaker_id", columns="label", values="file_path", aggfunc="count", fill_value=0)
        .reindex(index=speakers, columns=LABELS, fill_value=0)
    )
    totals = speaker_counts.sum(axis=0).to_numpy(dtype=float)
    class_totals = metadata.label.value_counts().reindex(LABELS, fill_value=0)
    if (class_totals == 0).any():
        raise ValueError(f"Metadata has no recordings for labels: {list(class_totals[class_totals == 0].index)}")

    test_pairs = list(combinations(seeded_speakers, n_test_speakers))
    validation_pairs = list(combinations(seeded_speakers, n_validation_speakers))
    best_score = float("inf")
    best_groups = None
    proportions = {
        "train": n_train_speakers / n_speakers,
        "validation": n_validation_speakers / n_speakers,
        "test": n_test_speakers / n_speakers,
    }
    for test_group in test_pairs:
        test_set = set(test_group)
        for validation_group in validation_pairs:
            validation_set = set(validation_group)
            if test_set & validation_set:
                continue
            train_group = tuple(s for s in seeded_speakers if s not in test_set | validation_set)
            groups = {"train": train_group, "validation": validation_group, "test": test_group}
            score = 0.0
            for split_name, group in groups.items():
                observed = speaker_counts.loc[list(group)].sum(axis=0).to_numpy(dtype=float)
                expected = totals * proportions[split_name]
                # Equalise contribution of classes with different sample counts.
                score += float(np.square((observed - expected) / np.maximum(expected, 1.0)).mean())
                if np.any(observed == 0):
                    score += 1000.0 * int(np.sum(observed == 0))
            if score < best_score:
                best_score, best_groups = score, groups

    if best_groups is None:
        raise RuntimeError("Unable to construct a disjoint speaker-group split")
    split_frames = {
        name: metadata[metadata.speaker_id.astype(str).isin(group)].copy().reset_index(drop=True)
        for name, group in best_groups.items()
    }
    validate_split_boundaries(split_frames)
    print(
        "Speaker allocation: "
        f"train/validation/test = {len(best_groups['train'])}/{len(best_groups['validation'])}/{len(best_groups['test'])}; "
        f"balanced-class score={best_score:.6f}; seed={seed}"
    )
    return split_frames


def save_split_assignments(
    metadata: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    seed: int,
    csv_path: Path | None = None,
    json_path: Path | None = None,
) -> dict:
    """Persist per-recording assignments and a deterministic split manifest."""
    csv_path = Path(csv_path or PROCESSED_DIR / "split_assignments.csv")
    json_path = Path(json_path or PROCESSED_DIR / "split_manifest.json")
    coverage = validate_split_boundaries(splits)
    assigned = pd.concat(
        [frame.assign(split=name) for name, frame in splits.items()], ignore_index=True
    )
    if set(assigned.file_path.astype(str)) != set(metadata.file_path.astype(str)):
        raise ValueError("Split rows do not exactly cover the metadata recordings")
    assigned = assigned.sort_values("file_path").reset_index(drop=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    assigned.to_csv(csv_path, index=False)
    manifest = {
        "method": "deterministic exhaustive stratified speaker-group holdout",
        "seed": int(seed),
        "speaker_allocation": {k: len(v) for k, v in coverage["speakers"].items()},
        "speakers": coverage["speakers"],
        "class_counts": coverage["class_counts"],
        "dataset_signature_sha256": _dataset_signature(metadata),
        "assignment_csv": str(csv_path),
    }
    json_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved split assignments: {csv_path}")
    print(f"Saved split manifest: {json_path}")
    return manifest


def load_saved_splits(
    metadata: pd.DataFrame,
    csv_path: Path | None = None,
    json_path: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Load persisted assignments and reject stale data or speaker leakage."""
    csv_path = Path(csv_path or PROCESSED_DIR / "split_assignments.csv")
    json_path = Path(json_path or PROCESSED_DIR / "split_manifest.json")
    if not csv_path.is_file() or not json_path.is_file():
        raise FileNotFoundError("Saved split assignments are missing; run train_model.py --prepare-splits-only first.")
    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_signature_sha256") != _dataset_signature(metadata):
        raise ValueError("Saved split assignments are stale for this metadata; regenerate them before proceeding.")
    assignments = pd.read_csv(csv_path)
    if assignments.file_path.astype(str).duplicated().any():
        raise ValueError("Saved split assignments contain duplicate file paths")
    if set(assignments.file_path.astype(str)) != set(metadata.file_path.astype(str)):
        raise ValueError("Saved split assignments do not match current metadata rows")
    if not set(assignments.split.unique()).issubset(SPLIT_NAMES):
        raise ValueError("Saved split assignments contain an unknown split name")
    merged = metadata.merge(assignments[["file_path", "split"]], on="file_path", how="left", validate="one_to_one")
    if merged.split.isna().any():
        raise ValueError("Some metadata recordings have no saved split assignment")
    splits = {name: merged[merged.split == name].drop(columns="split").reset_index(drop=True) for name in SPLIT_NAMES}
    validate_split_boundaries(splits)
    return splits, manifest
