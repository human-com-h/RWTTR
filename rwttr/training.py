"""Training loop shared by the Stage 4.5 evaluation protocols."""

import math
import time

import numpy as np
import torch

from rwttr.engine import write_json


def train_to_validation(model, settings, device, output, train_batches, validate,
                        *, patience=10, official_clean=False, cosine=True, amp=True, crib_consistency=False):
    """Return the lowest-validation-MSE checkpoint and its training history."""
    if official_clean:
        optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                      weight_decay=settings.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings.epochs
    ) if cosine else None
    mixed_precision = amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=mixed_precision)
    best, best_epoch, state = math.inf, 0, None
    history, total_steps = [], 0
    for epoch in range(1, settings.epochs + 1):
        model.train()
        losses = []
        started = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        consistency = 0.1 * min((epoch - 1) / 4, 1.0) if crib_consistency else 0.0
        for values, mask, clean, clean_obs, phase, target, target_obs in train_batches():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=mixed_precision):
                loss = model.objective(values, mask, clean, phase, target, consistency,
                                       clean_obs=clean_obs, target_mask=target_obs)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if not official_clean:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        if len(losses) != settings.steps:
            raise RuntimeError(f"Expected {settings.steps} training batches, got {len(losses)}")
        total_steps += len(losses)
        train_loss = float(torch.stack(losses).mean())
        model.eval()
        score = float(validate(model))
        if not np.isfinite([train_loss, score]).all():
            raise FloatingPointError(f"Nonfinite loss on epoch {epoch}")
        history.append(dict(epoch=epoch, steps=total_steps, lr=lr, training_loss=train_loss,
                            validation_mse=score, wall_seconds=time.perf_counter() - started))
        write_json(output / "history.json", history)
        if score < best:
            best, best_epoch = score, epoch
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if scheduler is not None:
            scheduler.step()
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    model.eval()
    torch.save(state, output / "model.pt")
    return dict(best_epoch=best_epoch, best_validation_mse=best, total_steps=total_steps,
                epochs_completed=len(history), stopped_early=len(history) < settings.epochs,
                convergence_verified=len(history) - best_epoch >= patience)
