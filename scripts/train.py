"""
CLI entry point: train a diabetic retinopathy model.

Usage:
    python -m scripts.train --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import os
import sys

import yaml

# Ensure the repo root is on the path so that ``src`` is importable
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.dataset import build_train_val_datasets
from src.data.preprocessing import get_preprocess_fn
from src.models.factory import build_model
from src.training.trainer import train
from src.logging.comet_logger import (
    create_experiment,
    log_kappa_loss_experiment,
    log_mse_experiment,
    log_sparse_experiment,
)


def main():
    parser = argparse.ArgumentParser(description="Train a retinopathy model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()

    # ---- Load config ----
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]
    log_cfg = cfg["logging"]
    ckpt_cfg = cfg["checkpoints"]

    # ---- Preprocessing ----
    target_size = tuple(eval_cfg["image_size"])
    preprocess_fn = get_preprocess_fn(model_cfg["backbone"], target_size=target_size)

    # ---- Datasets ----
    label_encoding = data_cfg.get("label_encoding", "sparse")
    # Kappa-loss needs one-hot
    if model_cfg["variant"] == "kappa_loss":
        label_encoding = "onehot"

    train_ds, val_ds = build_train_val_datasets(
        tfrecord_dir=data_cfg["tfrecord_dir"],
        preprocess_fn=preprocess_fn,
        train_split=data_cfg.get("train_split", 17),
        val_fraction=data_cfg.get("val_fraction", 0.2),
        label_encoding=label_encoding,
        batch_size=data_cfg["batch_size"],
        prefetch=data_cfg["prefetch"],
        num_parallel_reads=data_cfg["num_parallel_reads"],
    )

    # ---- Model ----
    model = build_model(cfg)
    model.summary()

    # ---- Train ----
    variant = model_cfg["variant"]
    patience = train_cfg.get("early_stopping", {}).get("patience", 5)

    results = train(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        epochs=train_cfg["epochs"],
        checkpoint_dir=ckpt_cfg["save_dir"],
        best_model_name=ckpt_cfg["best_model_name"],
        variant=variant,
        patience=patience,
    )

    # ---- Save final model ----
    final_path = os.path.join(ckpt_cfg["save_dir"], "final_model.h5")
    model.save(final_path)
    print(f"Final model saved to {final_path}")

    # ---- Comet Logging ----
    if log_cfg.get("comet_enabled", False):
        experiment = create_experiment(log_cfg["comet_api_key"], log_cfg["comet_project"])
        exp_name = log_cfg.get("experiment_name", "")
        exp_tag = log_cfg.get("experiment_tag", "")

        if variant in ("mse", "mse_da"):
            log_mse_experiment(
                results["history"], model, results["training_time"],
                results["kappa_callback"], experiment, exp_name, exp_tag,
            )
        elif variant == "kappa_loss":
            log_kappa_loss_experiment(
                results["history"], model, results["training_time"],
                experiment, exp_name, exp_tag,
            )
        else:
            log_sparse_experiment(
                results["history"], model, results["training_time"],
                experiment, exp_name, exp_tag,
            )
        experiment.end()
        print("Comet experiment logged and ended.")


if __name__ == "__main__":
    main()
