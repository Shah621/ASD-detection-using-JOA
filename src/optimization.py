import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, cross_val_score

class BinaryJOA:
    """
    Binary Jellyfish Optimization Algorithm (JOA) for Feature Selection.
    Based on the paper: "Prediction of Heart Disease Based on Machine Learning Using Jellyfish Optimization Algorithm"
    
    Attributes:
        obj_func (callable): Objective function to minimize (1 - accuracy).
        num_features (int): Total number of features in the dataset.
        pop_size (int): Population size (number of jellyfish).
        iterations (int): Maximum number of iterations.
        beta (float): Distribution coefficient (default: 3.0).
        gamma (float): Motion coefficient (default: 0.1).
    """
    def __init__(self, obj_func, num_features, pop_size=20, iterations=50, beta=3.0, gamma=0.1):
        self.obj_func = obj_func
        self.num_features = num_features
        self.pop_size = pop_size
        self.iterations = iterations
        self.beta = beta
        self.gamma = gamma
        self.lb = 0  # Lower bound for binary (not strictly used but for consistency)
        self.ub = 1  # Upper bound for binary
        
    def sigmoid(self, x):
        """Sigmoid transfer function to convert continuous values to probabilities."""
        return 1 / (1 + np.exp(-x))
    
    def transfer_to_binary(self, continuous_pos):
        """Converts continuous position to binary features mask."""
        # Using simple transfer function:
        # If sigmoid(x) > rand, then 1, else 0
        probs = self.sigmoid(continuous_pos)
        mask = (probs > np.random.rand(self.num_features)).astype(int)
        
        # Ensure at least one feature is selected
        if np.sum(mask) == 0:
            mask[np.random.randint(0, self.num_features)] = 1
            
        return mask

    def optimize(self):
        """
        Executes the Binary JOA optimization process.
        
        Returns:
            best_mask (np.array): Binary mask of selected features.
            best_fitness (float): Best fitness value (1 - accuracy).
            convergence_curve (list): List of best fitness values per iteration.
        """
        # 1. Initialization
        # Initialize population with random values between -1 and 1 for continuous space
        # We work in continuous space and map to binary for evaluation
        X = np.random.uniform(-1, 1, (self.pop_size, self.num_features))
        
        # Calculate initial fitness
        fitness = np.zeros(self.pop_size)
        best_fitness = float('inf')
        best_pos = np.zeros(self.num_features) # Continuous
        best_mask = np.zeros(self.num_features) # Binary
        
        convergence_curve = []

        print(f"Starting JOA Optimization (Pop={self.pop_size}, Iter={self.iterations})")

        # Initial evaluation
        for i in range(self.pop_size):
            mask = self.transfer_to_binary(X[i])
            fit = self.obj_func(mask)
            fitness[i] = fit
            
            if fit < best_fitness:
                best_fitness = fit
                best_pos = X[i].copy()
                best_mask = mask.copy()
        
        convergence_curve.append(best_fitness)
        print(f"Initial Best Fitness: {best_fitness:.4f}")

        # Main Loop
        for t in range(1, self.iterations + 1):
            
            # Update mean location of jellyfish (mu)
            mean_pos = np.mean(X, axis=0)
            
            # Calculate time control mechanism c(t) - Equation 14
            # c(t) = |(1 - t/MaxT) * (2*rand - 1)|
            c_t = abs((1 - t / self.iterations) * (2 * np.random.rand() - 1))
            
            for i in range(self.pop_size):
                
                # Equation 14 check
                if c_t >= 0.5:
                    # OCEAN CURRENT MOVEMENT (Equation 10)
                    # trend = X* - beta * rand * mu
                    # Xi(t+1) = Xi(t) + rand * (X* - beta * rand * mu)
                    
                    rand1 = np.random.rand()
                    rand2 = np.random.rand()
                    
                    trend = best_pos - self.beta * rand1 * mean_pos
                    X[i] = X[i] + rand2 * trend
                    
                else:
                    # JELLYFISH SWARM (Type B)
                    rand_val = np.random.rand()
                    
                    if rand_val > (1 - c_t):
                        # PASSIVE MOTION (Equation 11)
                        # Xi(t+1) = Xi(t) + gamma * rand * (Ub - Lb)
                        # Here bounds are ideally [-1, 1] for our continuous representation
                        
                        step = self.gamma * np.random.rand() * (1 - (-1)) # Ub=1, Lb=-1 approximately
                        X[i] = X[i] + step
                        
                    else:
                        # ACTIVE MOTION (Equation 12 & 13)
                        # Pick random jellyfish j
                        j = np.random.randint(0, self.pop_size)
                        while j == i:
                            j = np.random.randint(0, self.pop_size)
                            
                        # Compare fitness
                        direction = np.zeros(self.num_features)
                        if fitness[i] >= fitness[j]: # i is worse (minimization), move towards j
                            step = np.random.rand() * (X[j] - X[i])
                        else: # i is better, move away from j
                            step = np.random.rand() * (X[i] - X[j])
                            
                        X[i] = X[i] + step

            # Boundary handling (keep in -6 to 6 range for sigmoid stability)
            X = np.clip(X, -6, 6)
            
            # Evaluation
            for i in range(self.pop_size):
                mask = self.transfer_to_binary(X[i])
                
                # Check if mask has at least one feature
                if np.sum(mask) == 0:
                    mask[np.random.randint(0, self.num_features)] = 1
                
                new_fitness = self.obj_func(mask)
                
                # Greedy selection
                if new_fitness < fitness[i]:
                    fitness[i] = new_fitness
                    # Update global best
                    if new_fitness < best_fitness:
                        best_fitness = new_fitness
                        best_pos = X[i].copy()
                        best_mask = mask.copy()
            
            convergence_curve.append(best_fitness)
            if t % 10 == 0:
                print(f"Iteration {t}: Best Fitness = {best_fitness:.4f}")

        return best_mask, best_fitness, convergence_curve
