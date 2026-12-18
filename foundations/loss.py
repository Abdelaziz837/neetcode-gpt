import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        y_pred = np.clip(y_pred , 1e-7, 1-1e-7)
        loss = 0
        for i in range(len(y_true)):
           term1 = (y_true[i]*np.log(y_pred[i]))
           term2 = ((1 - y_true[i])*np.log(1 - y_pred[i]))
           loss += term1 + term2           
        loss = -loss / len(y_true) 
        return round(loss,4)            

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        x,y = y_true.shape
        loss = 0

        y_pred = np.clip(y_pred, 1e-7, 1 - (1e-7))
        for i in range(x):
            for c in range(y):
                loss += y_true[i][c]*np.log(y_pred[i][c])
        loss = -loss / x        
        return round(loss,4)        

