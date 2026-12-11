"""Evaluate the selected checkpoint once on the saved held-out speakers.

Use ``--smoke-test`` to validate the CLI with synthetic tensors and a temporary
checkpoint. The normal path refuses missing/stale splits or speaker overlap.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "best_model.pth")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--smoke-test", action="store_true",
                        help="evaluate synthetic data with a temporary checkpoint only")
    return parser


def _smoke_test() -> None:
    import numpy as np
    import torch
    import pandas as pd
    from torch.utils.data import DataLoader, TensorDataset
    from silentcare_audio.config import FEATURES, LABELS, LABEL_TO_INDEX
    from silentcare_audio.evaluation import evaluate_predictions
    from silentcare_audio.model import LogMelCNN

    x = torch.randn(12, 1, 64, 126)
    y = torch.tensor([0, 1, 2, 3, 4, 5] * 2, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    first_x, first_y = next(iter(loader))
    assert first_x.shape == (4, 1, 64, 126) and first_y.shape == (4,)
    model = LogMelCNN(num_classes=len(LABELS)).eval()
    with TemporaryDirectory(prefix="silentcare-eval-smoke-") as temp:
        checkpoint_path = Path(temp) / "best_model.pth"
        torch.save({
            "model_state": model.state_dict(),
            "label_mapping": LABEL_TO_INDEX,
            "feature_config": FEATURES.to_dict(),
            "normalization": {"mean": 0.0, "std": 1.0},
        }, checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        restored = LogMelCNN(num_classes=len(LABELS))
        restored.load_state_dict(checkpoint["model_state"])
        restored.eval()
        truth, prediction = [], []
        with torch.no_grad():
            for batch_x, batch_y in loader:
                logits = restored(batch_x)
                if not torch.isfinite(logits).all():
                    raise AssertionError("Non-finite logits in test CLI smoke")
                truth.extend(batch_y.tolist())
                prediction.extend(logits.argmax(dim=1).tolist())
        metrics = evaluate_predictions(truth, prediction)
        if np.asarray(metrics["confusion_matrix"]).shape != (6, 6):
            raise AssertionError("Confusion matrix does not include all six classes")
        pd.DataFrame(metrics["per_class"]).T.to_csv(Path(temp) / "classification_report.csv")
        (Path(temp) / "metrics.json").write_text(
            json.dumps({k: float(metrics[k]) for k in
                        ("accuracy", "macro_precision", "macro_recall", "macro_f1")}, indent=2),
            encoding="utf-8",
        )
    print("TEST CLI SMOKE PASSED: DataLoader batches, checkpoint reload, inference, and six-class metrics.")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.smoke_test:
        _smoke_test()
        return 0

    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from silentcare_audio.config import CACHE_DIR, FEATURES, LABELS, LABEL_TO_INDEX, PROCESSED_DIR
    from silentcare_audio.dataset import AudioFeatureDataset
    from silentcare_audio.evaluation import evaluate_predictions, misclassified_table
    from silentcare_audio.features import cache_features, validate_cache
    from silentcare_audio.model import LogMelCNN
    from silentcare_audio.splits import load_saved_splits

    metadata_path = PROCESSED_DIR / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing audited metadata: {metadata_path}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {args.checkpoint}; train and validate first.")
    metadata = pd.read_csv(metadata_path)
    splits, manifest = load_saved_splits(metadata)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("label_mapping") != LABEL_TO_INDEX:
        raise ValueError("Checkpoint label mapping differs from the current project configuration")
    if checkpoint.get("feature_config") != FEATURES.to_dict():
        raise ValueError("Checkpoint preprocessing configuration differs from the current project configuration")
    if checkpoint.get("split_signature_sha256") != manifest["dataset_signature_sha256"]:
        raise ValueError("Checkpoint and saved split manifest refer to different metadata")
    test_speakers = set(splits["test"].speaker_id.astype(str))
    selected_speakers = set(checkpoint.get("train_speakers", [])) | set(checkpoint.get("validation_speakers", []))
    if test_speakers & selected_speakers:
        raise AssertionError(f"Test speakers overlapped model selection speakers: {sorted(test_speakers & selected_speakers)}")
    if test_speakers != set(checkpoint.get("test_speakers", [])):
        raise ValueError("Checkpoint test speakers do not match the saved held-out split")

    test_rows = splits["test"]
    if (CACHE_DIR / "manifest.json").is_file():
        validate_cache(CACHE_DIR)
    cache_features(test_rows, CACHE_DIR)
    norm = checkpoint.get("normalization") or {"mean": 0.0, "std": 1.0}
    dataset = AudioFeatureDataset(test_rows, norm["mean"], norm["std"], CACHE_DIR)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    model = LogMelCNN(num_classes=len(LABELS))
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for features, labels in loader:
            logits = model(features.to(device))
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    metrics = evaluate_predictions(y_true, y_pred, labels=LABELS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation_metrics.json").write_text(json.dumps({
        "accuracy": float(metrics["accuracy"]),
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": float(metrics["weighted_f1"]),
        "confusion_matrix": np.asarray(metrics["confusion_matrix"]).tolist(),
        "test_speakers": sorted(test_speakers),
        "checkpoint": str(args.checkpoint),
        "split_signature_sha256": manifest["dataset_signature_sha256"],
    }, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(metrics["per_class"]).T.to_csv(args.output_dir / "classification_report.csv")
    pd.DataFrame(metrics["confusion_matrix"], index=LABELS, columns=LABELS).to_csv(
        args.output_dir / "confusion_matrix.csv"
    )
    misclassified_table(test_rows.reset_index(drop=True), y_true, y_pred, LABELS).to_csv(
        args.output_dir / "misclassified_examples.csv", index=False
    )
    print(f"Held-out test speakers: {sorted(test_speakers)}")
    print("Final held-out test results:")
    for name in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        print(f"  {name}: {metrics[name]:.4f}")
    print(f"Saved reports to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
