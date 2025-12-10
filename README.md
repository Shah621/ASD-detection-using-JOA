# Heart Disease Prediction with JOA Optimization

## Overview
This repository implements a heart disease prediction system using the **Jellyfish Optimization Algorithm (JOA)** for hyperparameter tuning. The system compares model performance with default hyperparameters versus JOA-optimized hyperparameters across multiple machine learning algorithms.

## Project Structure
```
Fair diagnostics/
├─ src/
│  ├─ data_loader.py           # Load and clean CSV data
│  ├─ preprocessing.py         # Model-specific preprocessing pipelines
│  ├─ models.py                # Model definitions (LR, NB, SVM, RF, NN)
│  ├─ optimization.py          # JOA hyperparameter optimization
│  └─ feature_engineering.py   # Clinical feature engineering
├─ data/
│  └─ heart.csv                # Heart disease dataset
├─ requirements.txt            # Python dependencies
└─ README.md                   # This file
```

## Setup
```bash
# Clone the repo (if not already)
git clone <repo-url>
cd "Fair diagnostics"

# Install dependencies
pip install -r requirements.txt
```

## Models

The system supports five machine learning models:
- **Logistic Regression** - Linear classification with regularization
- **Naive Bayes** - Probabilistic classifier based on Bayes' theorem
- **Support Vector Machine (SVM)** - Kernel-based classification
- **Random Forest** - Ensemble of decision trees
- **Neural Network** - Multi-layer perceptron with backpropagation

## JOA Optimization

The Jellyfish Optimization Algorithm (JOA) is a nature-inspired metaheuristic algorithm that optimizes model hyperparameters by simulating the movement patterns of jellyfish in the ocean.

### Optimized Hyperparameters by Model:

- **Logistic Regression**: C (regularization strength)
- **Naive Bayes**: var_smoothing (variance smoothing)
- **Support Vector Machine**: C, gamma (kernel coefficient)
- **Random Forest**: n_estimators, max_depth, min_samples_split, min_samples_leaf
- **Neural Network**: hidden_layer_sizes, alpha (L2 regularization)

## Feature Engineering

The system includes clinical feature engineering to improve model performance:

### Interaction Features
- `Age_MaxHR_Interaction` - Age and maximum heart rate interaction
- `MaxHR_Age_Ratio` - Ratio of max heart rate to age

### Symptom Complexity
- `Symptom_Complexity` - Combined chest pain and exercise angina with ST depression

### Non-linear Transformations
- `Oldpeak_Squared`, `Oldpeak_Log` - Polynomial and logarithmic transformations
- `MaxHR_Squared` - Squared maximum heart rate

### Clinical Thresholds
- `Stage2_Hypertension` - Binary indicator for stage 2 hypertension (BP ≥ 160)
- `Very_High_Chol` - Binary indicator for very high cholesterol (≥ 280)

### Disease Complexity
- `Vessel_Score` - Squared number of major vessels (from fluoroscopy)
- `ST_Complex` - ST depression combined with ST slope

## Usage

To use the components in your own scripts:

```python
from src.data_loader import load_data
from src.models import get_models
from src.optimization import optimize_model
from src.feature_engineering import create_targeted_features
from sklearn.model_selection import train_test_split

# Load data
df = load_data('data/heart.csv')

# Apply feature engineering
df_eng = create_targeted_features(df)

# Prepare features and target
X = df_eng.drop(columns=['target'])
y = df_eng['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Get models
models = get_models()

# Optimize a specific model
optimized_svm = optimize_model("Support Vector Machine", X_train, y_train)

# Train and evaluate
optimized_svm.fit(X_train, y_train)
accuracy = optimized_svm.score(X_test, y_test)
print(f"Optimized SVM Accuracy: {accuracy:.4f}")
```

## Model-Specific Preprocessing

The preprocessing pipeline automatically adapts based on the model type:

- **Tree-based models** (Random Forest) and **Naive Bayes**: No feature scaling
- **Distance-based models** (SVM, Logistic Regression, Neural Network): StandardScaler applied

This ensures optimal performance for each model type.

## Dataset

The system uses the UCI Heart Disease dataset, which contains 14 attributes:

1. **age** - Age in years
2. **sex** - Sex (1 = male; 0 = female)
3. **cp** - Chest pain type (0-3)
4. **trestbps** - Resting blood pressure (mm Hg)
5. **chol** - Serum cholesterol (mg/dl)
6. **fbs** - Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)
7. **restecg** - Resting electrocardiographic results (0-2)
8. **thalach** - Maximum heart rate achieved
9. **exang** - Exercise induced angina (1 = yes; 0 = no)
10. **oldpeak** - ST depression induced by exercise
11. **slope** - Slope of peak exercise ST segment (0-2)
12. **ca** - Number of major vessels colored by fluoroscopy (0-3)
13. **thal** - Thallium stress test result (0-3)
14. **target** - Heart disease diagnosis (1 = disease; 0 = no disease)

## Requirements

See `requirements.txt` for the full list of dependencies. Main libraries include:
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn

## Future Work

- [ ] Implement cross-validation for more robust evaluation
- [ ] Add additional optimization algorithms (PSO, GA, etc.)
- [ ] Experiment with ensemble methods
- [ ] Test on additional medical datasets
- [ ] Implement feature selection techniques
- [ ] Add model interpretability tools (SHAP, LIME)

---

**Note**: This implementation focuses on achieving high accuracy through hyperparameter optimization using the Jellyfish Optimization Algorithm.

