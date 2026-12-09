"""Train against a validation set and restore the best epoch."""

from itertools import count
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from evaluation import accuracy


def save_checkpoint(path, contents):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(contents, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fit(model, train, validation, device, cfg, *, retrain=False, rows=None, mask=None, teacher=None,
        checkpoint_path=None, checkpoint_metadata=None):
    epochs = cfg.retrain_epochs if retrain else cfg.epochs
    if epochs is not None and (type(epochs) is not int or epochs < 1):
        raise ValueError("The epoch limit must be a positive integer or null.")
    if type(cfg.patience) is not int or cfg.patience < 1:
        raise ValueError("Patience must be a positive integer.")
    kwargs = {"lr": cfg.lr_retrain if retrain else cfg.lr, "weight_decay": cfg.weight_decay}
    if cfg.optimizer == "sgd":
        kwargs["momentum"] = 0.9
    optimizer = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg.optimizer](
        model.parameters(), **kwargs
    )
    best_accuracy = -1.0
    best_state = None
    best_epoch = 0
    history = []
    batch_norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    for epoch in count(1):
        model.train()
        for images, labels in train:
            singleton = len(labels) == 1
            if singleton:
                # Final feature maps can be 1x1 on small inputs.
                for layer in batch_norms:
                    layer.eval()
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            if rows is not None:
                labels = rows[labels]
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            if teacher is not None:
                temperature = 3.0
                with torch.no_grad():
                    teacher_logits = teacher(images)
                soft_loss = F.kl_div(F.log_softmax(logits / temperature, dim=1),
                                     F.softmax(teacher_logits / temperature, dim=1), reduction="batchmean")
                loss = 0.3 * loss + 0.7 * temperature ** 2 * soft_loss
            loss.backward()
            optimizer.step()
            if mask is not None:
                mask.apply(model)
            if singleton:
                for layer in batch_norms:
                    layer.train()

        val_accuracy = accuracy(model, validation, device, rows)
        history.append({"epoch": epoch, "validation_accuracy_pct": val_accuracy})
        print(f"Epoch {epoch}/{epochs if epochs is not None else 'unlimited'}, "
              f"validation accuracy {val_accuracy:.2f}%", flush=True)
        if val_accuracy > best_accuracy:
            best_accuracy, best_epoch = val_accuracy, epoch
            best_state = {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()}
            if checkpoint_path is not None:
                state = best_state
                if checkpoint_metadata is not None:
                    state = {**checkpoint_metadata, "state_dict": best_state, "best_epoch": best_epoch,
                             "validation_accuracy_pct": best_accuracy}
                save_checkpoint(checkpoint_path, state)
        if epoch - best_epoch >= cfg.patience:
            print(f"Early stopping after {cfg.patience} epochs without validation improvement.", flush=True)
            break
        if epochs is not None and epoch >= epochs:
            break

    model.load_state_dict(best_state)
    model.zero_grad(set_to_none=True)
    return {"best_epoch": best_epoch, "validation_accuracy_pct": best_accuracy,
            "epochs_completed": epoch, "stopped_early": epoch - best_epoch >= cfg.patience,
            "history": history}
