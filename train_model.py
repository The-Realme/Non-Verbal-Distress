"""Command-line entry point for speaker-independent VIVAE CNN training.

The default command trains on the persisted train/validation split only. Run
``--prepare-splits-only`` to review assignments without training, or
``--smoke-test`` for one synthetic optimizer step and a temporary checkpoint.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--prepare-splits-only", action="store_true",
                        help="save/inspect deterministic speaker groups without training")
    parser.add_argument("--smoke-test", action="store_true",
                        help="run one synthetic training batch and checkpoint round-trip only")
    return parser


def _smoke_test(seed: int) -> None:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from silentcare_audio.config import FEATURES, LABELS, LABEL_TO_INDEX
    from silentcare_audio.model import LogMelCNN
    from silentcare_audio.training import fit, seed_everything

    seed_everything(seed)
    x = torch.randn(6, 1, 64, 126)
    y = torch.arange(6, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=6, shuffle=False)
    batch_x, batch_y = next(iter(loader))
    assert batch_x.shape == (6, 1, 64, 126) and batch_y.shape == (6,)
    model = LogMelCNN(num_classes=len(LABELS))
    with TemporaryDirectory(prefix="silentcare-train-smoke-") as temp:
        checkpoint = Path(temp) / "best_model.pth"
        history_path = Path(temp) / "history.csv"
        history = fit(
            model, loader, loader, epochs=1, lr=3e-4, patience=1,
            checkpoint_path=checkpoint, history_path=history_path,
            label_mapping=LABEL_TO_INDEX, feature_config=FEATURES,
            normalization={"mean": 0.0, "std": 1.0},
        )
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
        restored = LogMelCNN(num_classes=len(LABELS))
        restored.load_state_dict(loaded["model_state"])
        restored.eval()
        with torch.no_grad():
            logits = restored(torch.zeros(2, 1, 64, 126))
        if logits.shape != (2, 6) or not torch.isfinite(logits).all():
            raise AssertionError("CNN smoke forward pass failed shape/finite checks")
        if not {"train_loss", "validation_loss", "validation_accuracy", "validation_macro_f1"}.issubset(history):
            raise AssertionError("Training history is missing required metrics")
        if loaded["label_mapping"] != LABEL_TO_INDEX or loaded["feature_config"] != FEATURES.to_dict():
            raise AssertionError("Checkpoint metadata round-trip failed")
    print("TRAIN CLI SMOKE PASSED: one synthetic Adam step, DataLoader batch, and checkpoint round-trip.")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise SystemExit("epochs, batch size, and learning rate must be positive")
    if args.smoke_test:
        _smoke_test(args.seed)
        return 0

    import pandas as pd
    from silentcare_audio.config import PROCESSED_DIR
    from silentcare_audio.splits import save_split_assignments, speaker_group_splits

    metadata_path = PROCESSED_DIR / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing {metadata_path}; run notebook 01 or python -m silentcare_audio.metadata first.")
    metadata = pd.read_csv(metadata_path)
    splits = speaker_group_splits(metadata, seed=args.seed)
    manifest = save_split_assignments(metadata, splits, args.seed)
    if args.prepare_splits_only:
        print("Split preparation complete; no model or training was run.")
        return 0

    import torch
    from silentcare_audio.config import CACHE_DIR, LABEL_TO_INDEX
    from silentcare_audio.dataset import AudioFeatureDataset, fit_feature_stats
    from silentcare_audio.features import cache_features, validate_cache
    from silentcare_audio.model import LogMelCNN
    from silentcare_audio.training import choose_device, fit, seed_everything

    seed_everything(args.seed)

    # Cache only train and validation waveforms. Test files are not loaded here.
    training_rows = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    if (CACHE_DIR / "manifest.json").is_file():
        validate_cache(CACHE_DIR)
    cache_features(training_rows, CACHE_DIR)
    mean, std = fit_feature_stats(splits["train"], CACHE_DIR)
    normalization = {"mean": mean, "std": std}
    train_ds = AudioFeatureDataset(splits["train"], mean, std, CACHE_DIR)
    validation_ds = AudioFeatureDataset(splits["validation"], mean, std, CACHE_DIR)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False
    )
    validation_loader = torch.utils.data.DataLoader(
        validation_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    model = LogMelCNN(num_classes=len(LABEL_TO_INDEX))
    checkpoint_metadata = {
        "split_seed": args.seed,
        "split_method": manifest["method"],
        "split_signature_sha256": manifest["dataset_signature_sha256"],
        "train_speakers": manifest["speakers"]["train"],
        "validation_speakers": manifest["speakers"]["validation"],
        "test_speakers": manifest["speakers"]["test"],
    }
    checkpoint_path = ROOT / "models" / "best_model.pth"
    history_path = ROOT / "reports" / "training_history.csv"
    print(f"Training on {len(train_ds)} recordings; validating on {len(validation_ds)} recordings.")
    print("Held-out test data is not loaded or evaluated during training.")
    choose_device()
    fit(
        model, train_loader, validation_loader, epochs=args.epochs,
        lr=args.learning_rate, patience=args.patience,
        checkpoint_path=checkpoint_path, history_path=history_path,
        label_mapping=LABEL_TO_INDEX, normalization=normalization,
        checkpoint_metadata=checkpoint_metadata,
    )
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Epoch metrics: {history_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
