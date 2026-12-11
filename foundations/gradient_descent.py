class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        # Objective function: f(x) = x^2
        # Derivative:         f'(x) = 2x
        # Update rule:        x = x - learning_rate * f'(x)
        # Round final answer to 5 decimal places
        weight = init
        for step in range(iterations):
            derv = 2 * weight
            weight = weight - (learning_rate * derv)

        return round(weight, 5)    

