import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        maximum_num = np.max(z)
        sum_num = np.sum(z)
        ex_sum = 0
        results = []
        for num in z :
            num = num - maximum_num
            ex_sum += np.exp(num)
        for num in z :
            num = num - maximum_num
            results.append(np.exp(num) / ex_sum)

        return np.round(results, 4)    


