import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        # Normalize x, then scale by gamma
        # Return result rounded to 4 decimal places as a list
        s = 0
        n = len(x)
        for i in range(n):
            s += x[i] ** 2
        rms = np.sqrt((s + eps) / n)
        x_hat = x / rms
        return np.round(x_hat * gamma,4)    

