"""Model training and evaluation utilities."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib
import os

def train(X, y, output_path='models/model.joblib', random_state=42):
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=random_state)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    probs = clf.predict_proba(X_val)[:,1]
    acc = accuracy_score(y_val, preds)
    auc = roc_auc_score(y_val, probs)
    joblib.dump(clf, output_path)
    return {'model_path': output_path, 'accuracy': acc, 'auc': auc}
