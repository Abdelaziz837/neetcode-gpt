import torch
import torch.nn as nn
from typing import List, Dict


class Solution:
    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.
        with torch.no_grad():
            res = []
            for layer in model:
                x = layer(x)
                if isinstance(layer, nn.Linear):
                    res.append(
                        {
                            "mean": round(x.mean().item(), 4),
                            "std": round(x.std().item(), 4),
                            "dead_fraction": round((x <= 0).all(dim=0).float().mean().item(), 4),
                        }
                    )
        return res

    def compute_gradient_stats(
        self, model: nn.Module, x: torch.Tensor, y: torch.Tensor
    ) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        model.zero_grad()
        out = model(x)
        loss = nn.MSELoss()(out, y)
        loss.backward()
        res = []

        with torch.no_grad():
            for layer in model.modules():
                if isinstance(layer, nn.Linear) and layer.weight.grad is not None:
                    grad = layer.weight.grad
                    res.append(
                        {
                            "mean": round(grad.mean().item(), 4),
                            "std": round(grad.std().item(), 4),
                            "norm": round(grad.norm().item(), 4),
                        }
                    )
        return res

    def diagnose(
        self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]
    ) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        for act in activation_stats:
            if act["dead_fraction"] > 0.5:
                return "dead_neurons"
        for grad in gradient_stats:
            if grad["norm"] > 1000:
                return "exploding_gradients"
        for grad in gradient_stats:
            if grad["norm"] < 1e-5:
                return "vanishing_gradients"
        for act in activation_stats:
            if act["std"] < 0.1:
                return "vanishing_gradients"
            if act["std"] > 10.0:
                return "exploding_gradients"
        return "healthy"
