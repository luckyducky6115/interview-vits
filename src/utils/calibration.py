from __future__ import annotations
import torch
import torch.nn as nn

class _ModelWithTemperature(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)

    def forward(self, x):
        logits = self.model(x)
        return logits / self.temperature

def temperature_scale(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    return logits / temperature

def fit_temperature(model, val_loader, device="cuda", label_key="expr_label"):
    model.eval()
    temperature = torch.ones(1, device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    nll = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        all_logits = []
        all_targets = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(device)
                y = batch[label_key].to(device)
                logits = model(x)
                all_logits.append(logits)
                all_targets.append(y)
        logits = torch.cat(all_logits, dim=0)
        targets = torch.cat(all_targets, dim=0)
        loss = nll(logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return temperature.detach()
