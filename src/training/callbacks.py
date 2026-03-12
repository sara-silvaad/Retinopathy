"""
Custom Keras callbacks for tracking quadratic-weighted Cohen's Kappa during training.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from sklearn.metrics import cohen_kappa_score

try:
    import tensorflow_addons as tfa
except ImportError:
    tfa = None  # Only needed by KappaMSECallback


class KappaSparseCallback(tf.keras.callbacks.Callback):
    """
    Compute quadratic-weighted Cohen's Kappa on train (1 batch) and val
    set after each epoch.  Implements early-stopping on val kappa and saves
    the best model.

    Use with **sparse** (integer) labels and softmax output.
    """

    def __init__(
        self,
        val_dataset: tf.data.Dataset,
        train_dataset: tf.data.Dataset,
        patience: int = 5,
        model_path: str = "best_kappa_model.h5",
        max_val_batches: int | None = None,
    ):
        super().__init__()
        self.val_dataset = val_dataset
        self.train_dataset = train_dataset
        self.patience = patience
        self.model_path = model_path
        self.max_val_batches = max_val_batches
        self.best_kappa = -1.0
        self.wait = 0

    def on_train_begin(self, logs=None):
        self.train_kappas: list[float] = []
        self.val_kappas: list[float] = []

    def on_epoch_end(self, epoch, logs=None):
        # --- Train kappa (1 batch for speed) ---
        y_true_train, y_pred_train = [], []
        for X, y in self.train_dataset.take(1):
            y_true_train.append(y.numpy())
            y_pred_train.append(np.argmax(self.model.predict(X, verbose=0), axis=-1))
        y_true_train = np.concatenate(y_true_train)
        y_pred_train = np.concatenate(y_pred_train)
        train_kappa = cohen_kappa_score(y_true_train, y_pred_train, weights="quadratic")
        self.train_kappas.append(train_kappa)

        # --- Val kappa ---
        val_ds = self.val_dataset
        if self.max_val_batches is not None:
            val_ds = val_ds.take(self.max_val_batches)

        y_true_val = np.concatenate([y.numpy() for _, y in val_ds])
        y_pred_val = np.argmax(self.model.predict(val_ds, verbose=0), axis=-1)
        val_kappa = cohen_kappa_score(y_true_val, y_pred_val, weights="quadratic")
        self.val_kappas.append(val_kappa)

        print(f"  train_kappa: {train_kappa:.4f}  |  val_kappa: {val_kappa:.4f}")

        # Early stopping & best-model saving
        if val_kappa > self.best_kappa:
            self.best_kappa = val_kappa
            self.wait = 0
            self.model.save(self.model_path)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                self.model.stop_training = True


class KappaMSECallback(tf.keras.callbacks.Callback):
    """
    Kappa callback for **MSE regression** models (single linear output).

    Predictions are clipped to ``[inferior, superior]`` and rounded to the
    nearest integer before computing kappa.
    """

    def __init__(
        self,
        val_dataset: tf.data.Dataset,
        train_dataset: tf.data.Dataset,
        inferior_limit: int = 0,
        superior_limit: int = 4,
        model_path: str = "best_model.h5",
    ):
        super().__init__()
        self.val_dataset = val_dataset
        self.train_dataset = train_dataset
        self.inf = inferior_limit
        self.sup = superior_limit
        self.model_path = model_path
        self.best_kappa = -1.0

    def on_train_begin(self, logs=None):
        self.train_kappas: list[float] = []
        self.val_kappas: list[float] = []
        self.accuracy_train: list[float] = []
        self.accuracy_val: list[float] = []

    def _predict_rounded(self, dataset):
        y_true_all, y_pred_all = [], []
        for X, y in dataset:
            y_true_all.append(y.numpy())
            pred = np.clip(np.round(self.model.predict(X, verbose=0)), self.inf, self.sup)
            y_pred_all.append(
                tf.squeeze(tf.cast(tf.convert_to_tensor(pred), dtype=tf.int32)).numpy()
            )
        y_true = np.concatenate(y_true_all)
        y_pred = np.concatenate(y_pred_all)
        return y_true, y_pred

    def on_epoch_end(self, epoch, logs=None):
        # Train metrics (1 batch for speed, like original notebook)
        y_true_train, y_pred_train = [], []
        for X, y in self.train_dataset.take(1):
            y_true_train.append(y.numpy())
            pred = np.clip(np.round(self.model.predict(X, verbose=0)), self.inf, self.sup)
            y_pred_train.append(
                tf.squeeze(tf.cast(tf.convert_to_tensor(pred), dtype=tf.int32)).numpy()
            )
        y_true_train = np.concatenate(y_true_train)
        y_pred_train = np.concatenate(y_pred_train)

        correct = tf.equal(y_true_train, y_pred_train)
        acc_train = tf.reduce_mean(tf.cast(correct, tf.float32)).numpy()
        self.accuracy_train.append(acc_train)

        metric = tfa.metrics.CohenKappa(num_classes=5, sparse_labels=True, weightage="quadratic")
        metric.update_state(y_true_train, y_pred_train)
        kappa_train = metric.result().numpy()
        self.train_kappas.append(kappa_train)

        # Val metrics (full dataset)
        y_true_val, y_pred_val = self._predict_rounded(self.val_dataset)
        correct = tf.equal(y_true_val, y_pred_val)
        acc_val = tf.reduce_mean(tf.cast(correct, tf.float32)).numpy()
        self.accuracy_val.append(acc_val)

        metric = tfa.metrics.CohenKappa(num_classes=5, sparse_labels=True, weightage="quadratic")
        metric.update_state(y_true_val, y_pred_val)
        kappa_val = metric.result().numpy()
        self.val_kappas.append(kappa_val)

        print(f"  train_kappa: {kappa_train:.4f}  |  val_kappa: {kappa_val:.4f}")

        if kappa_val > self.best_kappa:
            self.best_kappa = kappa_val
            self.model.save(self.model_path)
