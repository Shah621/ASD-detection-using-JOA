import pandas as pd
import numpy as np
import json
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

from src.data_loader import load_asd_data
from src.preprocessing import get_preprocessor_for_model
from src.models import get_models
from src.joa_feature_selection import select_features_with_joa
from src.visualization import plot_convergence, plot_performance_comparison

# Configuration
DATA_PATH = 'data/Data.csv'
# PRODUCTION PARAMETERS (From PDF)
POP_SIZE = 20        
ITERATIONS = 50      
TEST_SIZE = 0.3      # 30% for testing as per PDF

# Output Directory
RESULTS_DIR = 'results'
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

def calculate_metrics(y_true, y_pred, y_prob=None):
    """
    Calculate Sensitivity, Specificity, Accuracy, AUC.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0 # Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    accuracy = accuracy_score(y_true, y_pred)
    
    auc = 0
    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
        except:
            auc = 0.5 
            
    return {
        'Sensitivity': sensitivity,
        'Specificity': specificity,
        'Accuracy': accuracy,
        'AUC': auc
    }

def evaluate_model(model, X_train, y_train, X_test, y_test, model_name):
    """
    Train on Training Set, Evaluate on Test Set.
    """
    # Preprocessing check
    preprocessor = get_preprocessor_for_model(model_name)
    
    if preprocessor:
        X_train_scaled = preprocessor.fit_transform(X_train)
        X_test_scaled = preprocessor.transform(X_test)
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test
        
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    y_prob = None
    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
        except:
            pass
            
    return calculate_metrics(y_test, y_pred, y_prob)

def main():
    print("="*60)
    print("JOA ASD DIAGNOSTICS PIPELINE (Clean Train/Test Split)")
    print("="*60)
    print(f"Configuration: Pop={POP_SIZE}, Iter={ITERATIONS}, Test Size={TEST_SIZE}")
    
    # 1. Load Data
    try:
        df, X, y = load_asd_data(DATA_PATH)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Strict Train/Test Split (70/30) to prevent LEAKAGE
    print(f"\nSplitting Data (Train={1-TEST_SIZE:.0%}, Test={TEST_SIZE:.0%})...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=42, stratify=y)
    print(f"Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")

    # 3. Baseline Evaluation (All Features)
    print("\n" + "="*60)
    print("PHASE 1: BASELINE EVALUATION (ALL FEATURES)")
    print("="*60)
    
    models = get_models()
    baseline_results = []
    
    for name, model in models.items():
        metrics = evaluate_model(model, X_train, y_train, X_test, y_test, name)
        res = {'Model': name, 'Method': 'Baseline', **metrics}
        baseline_results.append(res)
        print(f"{name}: Accuracy={metrics['Accuracy']:.4f}, AUC={metrics['AUC']:.4f}")

    # 4. JOA Feature Selection (ONLY ON TRAINING DATA)
    print("\n" + "="*60)
    print("PHASE 2: JOA FEATURE SELECTION (TRAINING SET ONLY)")
    print("="*60)
    
    joa_results = []
    convergence_histories = {}
    selected_features_dict = {}
    
    for name, model in models.items():
        # RUN JOA ON X_TRAIN ONLY
        indices, best_fit, history = select_features_with_joa(
            X_train, y_train, name, pop_size=POP_SIZE, iterations=ITERATIONS
        )
        
        convergence_histories[name] = history
        feature_names = df.columns.drop('Class')[indices].tolist() 
        selected_features_dict[name] = feature_names
        
        print(f"Selected {len(indices)} features for {name}: {feature_names}")
        
        # Evaluate on SELECTED features (Using Test Set)
        X_train_sel = X_train[:, indices]
        X_test_sel = X_test[:, indices]
        
        # Re-initialize model to reset weights
        models_fresh = get_models()
        model_fresh = models_fresh[name]
        
        metrics = evaluate_model(model_fresh, X_train_sel, y_train, X_test_sel, y_test, name)
        res = {'Model': name, 'Method': 'JOA', **metrics}
        joa_results.append(res)
        print(f"{name} (JOA): Accuracy={metrics['Accuracy']:.4f}, AUC={metrics['AUC']:.4f}")

    # 5. Save and Plot Results
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    
    all_results = baseline_results + joa_results
    results_df = pd.DataFrame(all_results)
    
    csv_path = os.path.join(RESULTS_DIR, 'joa_asd_results.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")
    
    json_path = os.path.join(RESULTS_DIR, 'selected_features.json')
    with open(json_path, 'w') as f:
        json.dump(selected_features_dict, f, indent=4)
        
    plot_convergence(convergence_histories, save_path=os.path.join(RESULTS_DIR, 'joa_convergence_plots.png'))
    plot_performance_comparison(results_df, save_path=os.path.join(RESULTS_DIR, 'performance_comparison.png'))
    
    print("\nFINAL COMPARISON:")
    print(results_df.sort_values(['Model', 'Method']).to_string())

if __name__ == "__main__":
    main()
