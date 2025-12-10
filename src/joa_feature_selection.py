import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from src.optimization import BinaryJOA
from src.models import get_models

class JOAFeatureSelector:
    """
    Wrapper class to perform feature selection using Binary JOA.
    """
    def __init__(self, X, y, classifier, pop_size=20, iterations=50):
        self.X = X
        self.y = y
        self.classifier = classifier
        self.pop_size = pop_size
        self.iterations = iterations
        self.num_features = X.shape[1]
        
    def fitness_function(self, feature_mask):
        """
        Evaluate fitness of a feature subset using k-fold cross-validation.
        Objective: Minimize (1 - accuracy).
        """
        # Select features based on mask
        selected_indices = np.where(feature_mask == 1)[0]
        
        # If no features selected, return worst fitness
        if len(selected_indices) == 0:
            return 1.0
            
        X_subset = self.X[:, selected_indices]
        
        # 10-fold cross-validation as per PDF
        try:
            scores = cross_val_score(self.classifier, X_subset, self.y, cv=10, n_jobs=-1)
            mean_accuracy = scores.mean()
            return 1.0 - mean_accuracy
        except Exception as e:
            print(f"Error in fitness evaluation: {e}")
            return 1.0

    def select_features(self):
        """
        Runs JOA to select features.
        """
        joa = BinaryJOA(
            obj_func=self.fitness_function,
            num_features=self.num_features,
            pop_size=self.pop_size,
            iterations=self.iterations
        )
        
        best_mask, best_fitness, history = joa.optimize()
        
        selected_indices = np.where(best_mask == 1)[0]
        return selected_indices, 1.0 - best_fitness, history

def select_features_with_joa(X, y, model_name, pop_size=20, iterations=50):
    """
    Main interface to clean features using JOA for a specific model.
    """
    models = get_models()
    if model_name not in models:
        raise ValueError(f"Model {model_name} not found in available models.")
        
    classifier = models[model_name]
    
    print(f"\nrunning JOA Feature Selection for {model_name}...")
    selector = JOAFeatureSelector(X, y, classifier, pop_size, iterations)
    
    selected_indices, best_acc, history = selector.select_features()
    
    print(f"DONE. Selected {len(selected_indices)}/{X.shape[1]} features.")
    print(f"Best CV Accuracy: {best_acc:.4f}")
    
    return selected_indices, best_acc, history
