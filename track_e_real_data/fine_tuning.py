"""Fine-tuning utilities for adapting learned post-processors to real nano-CT data."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def freeze_encoder(
    model: nn.Module,
    prefixes: Tuple[str, ...] = ("encoder", "enc", "down", "inc"),
) -> int:
    """Freeze encoder/early-layer parameters and return number of frozen tensors."""
    frozen = 0
    if hasattr(model, "encoder") and isinstance(model.encoder, nn.Module):
        for param in model.encoder.parameters():
            param.requires_grad = False
            frozen += 1
        return frozen

    for name, param in model.named_parameters():
        if name.startswith(prefixes):
            param.requires_grad = False
            frozen += 1
    return frozen


def fine_tune_postprocessor(
    model: nn.Module,
    train_loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    val_loader: Optional[Iterable[Tuple[torch.Tensor, torch.Tensor]]] = None,
    lr: float = 1e-4,
    epochs: int = 10,
    freeze_enc: bool = True,
    device: str = "cpu",
    seed: int = 0,
) -> Dict[str, List[float]]:
    """Fine-tune a UNet or conditional post-processor on paired real scans."""
    torch.manual_seed(seed)
    model = model.to(device)
    if freeze_enc:
        freeze_encoder(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters remain after freezing encoder layers.")
    optimizer = torch.optim.Adam(trainable, lr=lr)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    for _ in range(epochs):
        model.train()
        train_losses: List[float] = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        history["train_loss"].append(float(sum(train_losses) / max(len(train_losses), 1)))

        if val_loader is not None:
            model.eval()
            val_losses: List[float] = []
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device)
                    y = y.to(device)
                    val_losses.append(float(F.mse_loss(model(x), y).item()))
            history["val_loss"].append(float(sum(val_losses) / max(len(val_losses), 1)))

    model.eval()
    return history
