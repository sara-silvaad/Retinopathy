"""
CLI entry point: evaluate a trained model checkpoint.

Usage:
    python -m scripts.evaluate --config configs/experiment.yaml --checkpoint checkpoints/best_model.h5

    # For MSE models with custom thresholds:
    python -m scripts.evaluate --config configs/experiment.yaml --checkpoint checkpoints/best_model.h5 --mse
"""

from __future__ import annotations

import argparse
import os
import sys

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.dataset import build_train_val_datasets
from src.data.preprocessing import get_preprocess_fn
from src.evaluation.evaluate import (
    evaluate_mse_model,
    evaluate_sparse_model,
    load_and_evaluate,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a retinopathy model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .h5 checkpoint")
    parser.add_argument("--mse", action="store_true", help="Use MSE evaluation with threshold tuning")
    parser.add_argument("--save-cm", type=str, default=None, help="Path to save confusion matrix image")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]

    target_size = tuple(eval_cfg["image_size"])
    preprocess_fn = get_preprocess_fn(model_cfg["backbone"], target_size=target_size)

    label_encoding = data_cfg.get("label_encoding", "sparse")
    if model_cfg["variant"] == "kappa_loss":
        label_encoding = "onehot"

    _, val_ds = build_train_val_datasets(
        tfrecord_dir=data_cfg["tfrecord_dir"],
        preprocess_fn=preprocess_fn,
        train_split=data_cfg.get("train_split", 17),
        val_fraction=data_cfg.get("val_fraction", 0.2),
        label_encoding=label_encoding,
        batch_size=data_cfg["batch_size"],
        prefetch=data_cfg["prefetch"],
        num_parallel_reads=data_cfg["num_parallel_reads"],
    )

    from tensorflow import keras
    model = keras.models.load_model(args.checkpoint)
    print(f"Loaded model from {args.checkpoint}")

    class_names = eval_cfg.get("class_names", None)

    if args.mse:
        thresholds = eval_cfg.get("mse_thresholds", None)
        if thresholds:
            thresholds = [thresholds]  # wrap in list for evaluate_mse_model
        results = evaluate_mse_model(model, val_ds, thresholds_list=thresholds, class_names=class_names)
    else:
        results = evaluate_sparse_model(model, val_ds, class_names=class_names, save_path=args.save_cm)

    print("\n=== Evaluation Results ===")
    for k, v in results.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
