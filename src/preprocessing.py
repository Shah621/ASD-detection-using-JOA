from sklearn.preprocessing import StandardScaler
import pandas as pd

def standardize_features(X, feature_names=None):
    """
    Standardize features (mean=0, std=1).
    Useful for SVM and ANN.
    
    Args:
        X: Feature matrix
        feature_names: Optional list of feature names to identify which to scale
        
    Returns:
        X_scaled: Scaled feature matrix
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled

def get_preprocessor_for_model(model_name):
    """
    Returns whether scaling is recommended for a given model.
    """
    # Tree-based models and Naive Bayes generally don't require scaling
    # SVM and Neural Networks DO require scaling
    
    start_scaling = ["Support Vector Machine", "Neural Network", "Logistic Regression"]
    
    if model_name in start_scaling:
        return StandardScaler()
    else:
        return None
