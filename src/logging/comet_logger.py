"""
Comet ML logging utilities for all experiment types.
"""

from __future__ import annotations

from typing import Optional


def log_sparse_experiment(
    history,
    model,
    training_time: float,
    experiment,
    experiment_name: str,
    experiment_tag: str,
) -> None:
    """
    Log a sparse-categorical cross-entropy experiment to Comet.

    Expects ``history.history`` to contain ``accuracy``, ``val_accuracy``,
    ``loss``, ``val_loss``, ``cohen_kappa``, ``val_cohen_kappa``.
    """
    experiment.set_name(experiment_name)
    experiment.add_tags([experiment_tag])

    h = history.history
    keys = ["accuracy", "val_accuracy", "loss", "val_loss", "cohen_kappa", "val_cohen_kappa"]
    metric_names = [
        "Training accuracy", "Validation accuracy",
        "Loss", "Validation loss",
        "Kappa", "Validation Kappa",
    ]

    n_epochs = len(h.get("loss", []))
    for step in range(n_epochs):
        metrics_step = {}
        for key, name in zip(keys, metric_names):
            if key in h:
                metrics_step[name] = h[key][step]
        experiment.log_metrics(metrics_step, step=step)

    experiment.log_metric("training_time", training_time)
    _log_model_info(model, experiment)


def log_mse_experiment(
    history,
    model,
    training_time: float,
    kappa_callback,
    experiment,
    experiment_name: str,
    experiment_tag: str,
) -> None:
    """
    Log an MSE regression experiment to Comet.

    Uses the custom *kappa_callback* to retrieve per-epoch kappa values.
    """
    experiment.set_name(experiment_name)
    experiment.add_tags([experiment_tag])

    # Kappa metrics from callback
    for step, (kt, kv) in enumerate(
        zip(kappa_callback.train_kappas, kappa_callback.val_kappas)
    ):
        metrics = {"Kappa": kt, "Kappa validation": kv}
        if hasattr(kappa_callback, "accuracy_train"):
            metrics["Accuracy"] = kappa_callback.accuracy_train[step]
            metrics["Accuracy validation"] = kappa_callback.accuracy_val[step]
        experiment.log_metrics(metrics, step=step)

    # Loss from history
    h = history.history
    for step, (loss, val_loss) in enumerate(zip(h["loss"], h["val_loss"])):
        experiment.log_metrics({"Loss": loss, "Validation loss": val_loss}, step=step)

    experiment.log_metric("training_time", training_time)
    _log_model_info(model, experiment)


def log_kappa_loss_experiment(
    history,
    model,
    training_time: float,
    experiment,
    experiment_name: str,
    experiment_tag: str,
) -> None:
    """
    Log a Kappa-Loss experiment to Comet.

    Expects ``history.history`` to contain ``loss``, ``val_loss``,
    ``cohen_kappa``, ``val_cohen_kappa``.
    """
    experiment.set_name(experiment_name)
    experiment.add_tags([experiment_tag])

    h = history.history
    keys = ["loss", "val_loss", "cohen_kappa", "val_cohen_kappa"]
    names = ["Loss", "Validation loss", "Kappa", "Validation Kappa"]

    n_epochs = len(h.get("loss", []))
    for step in range(n_epochs):
        metrics_step = {}
        for key, name in zip(keys, names):
            if key in h:
                metrics_step[name] = h[key][step]
        experiment.log_metrics(metrics_step, step=step)

    experiment.log_metric("training_time", training_time)
    _log_model_info(model, experiment)


def _log_model_info(model, experiment) -> None:
    """Log model summary and learning rate."""
    try:
        import io
        buf = io.StringIO()
        model.summary(print_fn=lambda x: buf.write(x + "\n"))
        experiment.log_text(buf.getvalue())
    except Exception:
        pass

    try:
        lr = model.optimizer.learning_rate.numpy()
        experiment.log_parameter("learning_rate", lr)
    except Exception:
        pass


def create_experiment(api_key: str, project_name: str):
    """Create and return a ``comet_ml.Experiment``."""
    from comet_ml import Experiment
    return Experiment(api_key=api_key, project_name=project_name)
