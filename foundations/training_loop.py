import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def mse(self, target : NDArray[np.float64], pred: NDArray[np.float64]) -> NDArray[float64]:
        n = len(target)
        return (1 / n) * sum((pred - target)**2)

    
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        # X: (n_samples, n_features)
        # y: (n_samples, targets)
        # epochs: number of training iterations
        # lr: learning rate
        #
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        # Initialize w = zeros, b = 0
        # return (np.round(w, 5), round(b, 5))
        n_sam, n_feat = X.shape
        w = np.zeros(n_feat)
        b = 0
        for _ in range(epochs):
            y_hat = X @ w + b
            loss = self.mse(y,y_hat)
            dl_dw = (2/n_sam) * X.T @ (y_hat - y)
            dl_db = (2/n_sam) * np.sum(y_hat - y)
            w = w - lr*dl_dw
            b = b - lr*dl_db
        
        return (np.round(w,5), np.round(b,5))
            


        
