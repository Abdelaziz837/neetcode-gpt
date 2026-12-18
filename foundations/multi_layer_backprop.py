import numpy as np
from typing import List


class Solution:
    def relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    def compute_loss(self, predictions: np.ndarray, y_true: np.ndarray) -> float:
        return np.mean((predictions - y_true) ** 2)

    def forward_and_backward(self,
                             x: List[float],
                             W1: List[List[float]], b1: List[float],
                             W2: List[List[float]], b2: List[float],
                             y_true: List[float]) -> dict:
        x = np.array(x, dtype=float)
        W1 = np.array(W1, dtype=float)
        b1 = np.array(b1, dtype=float)
        W2 = np.array(W2, dtype=float)
        b2 = np.array(b2, dtype=float)
        y_true = np.array(y_true, dtype=float)

        # Forward: W @ input + b
        y1 = W1 @ x + b1
        z1 = self.relu(y1)
        predictions = W2 @ z1 + b2
        loss = self.compute_loss(predictions, y_true)

        # Backward
        n = len(y_true)
        dl_dz2 = 2 * (predictions - y_true) / n
        dl_dw2 = np.outer(dl_dz2, z1)
        dl_db2 = dl_dz2

        dl_dz1 = W2.T @ dl_dz2
        relu_grad = (y1 > 0).astype(float)
        dl_dy1 = dl_dz1 * relu_grad

        dl_dw1 = np.outer(dl_dy1, x)
        dl_db1 = dl_dy1

        return {
            'loss': round(float(loss), 4),
            'dW1': np.round(dl_dw1, 4).tolist(),
            'db1': np.round(dl_db1, 4).tolist(),
            'dW2': np.round(dl_dw2, 4).tolist(),
            'db2': np.round(dl_db2, 4).tolist(),
        }
