import pandas as pd
from silentcare_audio.config import LABELS
from silentcare_audio.splits import load_saved_splits, save_split_assignments, speaker_group_splits


def synthetic_metadata():
    rows = []
    for speaker in range(1, 12):
        for label in LABELS:
            for item in range(2):
                path = f"synthetic/S{speaker:02d}_{label}_{item}.wav"
                rows.append({"file_path": path, "filename": path.rsplit("/", 1)[-1],
                             "speaker_id": f"S{speaker:02d}", "label": label,
                             "intensity": "low", "recording_index": item})
    return pd.DataFrame(rows)


def test_group_splits_are_disjoint_reproducible_and_cover_classes(tmp_path):
    metadata = synthetic_metadata()
    first = speaker_group_splits(metadata, seed=19)
    second = speaker_group_splits(metadata, seed=19)
    assert {k: sorted(v.speaker_id.unique()) for k, v in first.items()} == {
        k: sorted(v.speaker_id.unique()) for k, v in second.items()
    }
    assert [len(first[k].speaker_id.unique()) for k in ("train", "validation", "test")] == [7, 2, 2]
    assert all(set(frame.label) == set(LABELS) for frame in first.values())

    csv_path, json_path = tmp_path / "splits.csv", tmp_path / "splits.json"
    save_split_assignments(metadata, first, 19, csv_path, json_path)
    loaded, manifest = load_saved_splits(metadata, csv_path, json_path)
    assert manifest["seed"] == 19
    assert {k: sorted(v.speaker_id.unique()) for k, v in first.items()} == {
        k: sorted(v.speaker_id.unique()) for k, v in loaded.items()
    }
