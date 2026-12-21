import time
import numpy as np
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance


def run_model(model_name, X_train, X_test, y_train, y_test, seed=42):
  
    start = time.time()

    
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)
        model.fit(X_train, y_train)

    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier(max_depth=18, class_weight="balanced", random_state=seed)
        model.fit(X_train, y_train)

    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=100, max_depth=18, class_weight="balanced",
            n_jobs=-1, random_state=seed
        )
        model.fit(X_train, y_train)

    elif model_name == "Gradient Boosting":
        
        model = HistGradientBoostingClassifier(max_iter=100, max_depth=12, random_state=seed)
        model.fit(X_train, y_train, sample_weight=sample_weights)

    elif model_name == "MLP (Neural Network)":
        model = MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=30,
            early_stopping=True, random_state=seed
        )
        model.fit(X_train, y_train)

    else:
        raise ValueError(f"Unknown model: {model_name}")

    y_pred = model.predict(X_test)
    elapsed = time.time() - start
    return y_pred, model, elapsed


def get_feature_importance(model, X_test, y_test, feature_names, top_n=10):
    
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
    elif hasattr(model, "coef_"):
        imps = np.mean(np.abs(model.coef_), axis=0)
    else:
        
        n_sub = min(len(X_test), 400)
        res = permutation_importance(
            model, X_test[:n_sub], y_test[:n_sub],
            n_repeats=3, random_state=42, scoring="f1_macro"
        )
        imps = np.maximum(0, res.importances_mean)

    idx = np.argsort(imps)[::-1][:top_n]
    return [feature_names[i] for i in idx], [float(imps[i]) for i in idx]