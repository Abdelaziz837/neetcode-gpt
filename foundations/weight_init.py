import torch
import torch.nn as nn
import math
from typing import List
import numpy as np


class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        std = (2 / (fan_in + fan_out)) ** 0.5
        matrix = std * torch.randn(fan_out,fan_in)
        return torch.round(matrix,decimals=4).tolist()
        

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        std = (2 / fan_in) ** 0.5
        matrix = std * torch.randn(fan_out,fan_in)
        return torch.round(matrix,decimals=4).tolist()


    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        # Use torch.manual_seed(0) once at the start.
        # Sample all weights in layer order with torch.randn(out_dim, in_dim) * std:
        # first (hidden_dim, input_dim), then (hidden_dim, hidden_dim).
        # Keep weights unrounded; do not call the init helpers, which reset the seed.
        # Then sample x = torch.randn(1, input_dim) without resetting the seed.
        # Apply x = torch.relu(x @ W.T) at every layer, with no biases.
        # Return the std of activations after each layer, rounded to 2 decimals.
        # Use round(x.std().item(), 2) with PyTorch's default sample std.    
        torch.manual_seed(0)
        init = init_type.lower()

        weights = []
        for i in range(num_layers):
            in_d = input_dim if i == 0 else hidden_dim
            out_d = hidden_dim

            if init == 'xavier':
                std = (2.0 / (in_d + out_d)) ** 0.5
            elif init == 'kaiming':
                std = (2.0 / (in_d)) ** 0.5
            else :
                std = 1.0

            weights.append(torch.randn(in_d,out_d) * std)

        x = torch.randn(1 , input_dim) 
        stds = []

        for w in weights:
            x = torch.relu(x @ w.T)
            stds.append(round(x.std().item(), 2))

        return stds    


        


