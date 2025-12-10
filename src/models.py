from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

def get_models():
    """
    Returns a dictionary of models to be trained, matching the PDF's model list.
    
    Models:
    - ANN (MLP)
    - Decision Tree
    - AdaBoost
    - SVM
    """
    models = {
        "ANN": MLPClassifier(hidden_layer_sizes=(100,), activation='relu', solver='adam', max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=42),
        "SVM": SVC(kernel='rbf', probability=True, random_state=42),  # RBF kernel is generally standard
        # Keeping others for compatibility if needed, but focus is on the above 4 from the PDF
        "Random Forest": RandomForestClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
    }
    return models
