"""
High-level training orchestration.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import tensorflow as tf
from tensorflow import keras

from src.training.callbacks import KappaMSECallback, KappaSparseCallback


def train(
    model: keras.Model,
    train_dataset: tf.data.Dataset,
    val_dataset: tf.data.Dataset,
    epochs: int = 10,
    checkpoint_dir: str = "checkpoints",
    best_model_name: str = "best_model.h5",
    variant: str = "sparse",
    patience: int = 5,
    use_kappa_callback: bool = True,
) -> dict:
    """
    Train *model* and return a results dict containing history, training time,
    and (optionally) the kappa callback.

    Parameters
    ----------
    model : keras.Model
    train_dataset, val_dataset : tf.data.Dataset
    epochs : int
    checkpoint_dir : str
    best_model_name : str
    variant : str
        ``"sparse"``, ``"sparse_da"``, ``"sparse_regularized"``,
        ``"mse_da"``, ``"mse"``, ``"kappa_loss"``.
    patience : int
        Early-stopping patience (only when *use_kappa_callback* is True).
    use_kappa_callback : bool
        Whether to attach the custom kappa callback.

    Returns
    -------
    dict with keys ``"history"``, ``"training_time"``, ``"kappa_callback"``
        (the last one is ``None`` when *use_kappa_callback* is False).
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    model_path = os.path.join(checkpoint_dir, best_model_name)

    callbacks = []
    kappa_cb = None

    if use_kappa_callback:
        is_mse = variant in ("mse", "mse_da")
        if is_mse:
            kappa_cb = KappaMSECallback(
                val_dataset=val_dataset,
                train_dataset=train_dataset,
                model_path=model_path,
            )
        else:
            kappa_cb = KappaSparseCallback(
                val_dataset=val_dataset,
                train_dataset=train_dataset,
                patience=patience,
                model_path=model_path,
            )
        callbacks.append(kappa_cb)

    start = time.time()
    history = model.fit(
        train_dataset,
        epochs=epochs,
        validation_data=val_dataset,
        callbacks=callbacks,
    )
    training_time = time.time() - start

    print(f"\nTraining completed in {training_time:.1f}s")

    return {
        "history": history,
        "training_time": training_time,
        "kappa_callback": kappa_cb,
    }
