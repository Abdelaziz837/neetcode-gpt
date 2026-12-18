import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def relu(self, x : np.ndarray) -> np.ndarray:
        return np.maximum(0,x)
    
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        
        num_layers= len(weights)


        for layer in range(num_layers):
            x = x @ weights[layer] + biases[layer]
            if layer < num_layers - 1:
                x = self.relu(x)

        
        return np.round(x,5)    


