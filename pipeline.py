import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import joblib
import os
import json

def run_ml_pipeline():
    """
    Complete Machine Learning Pipeline for Friendship Behavior Analysis
    """
    print("Starting Machine Learning Pipeline...\n")
    
    data_path = 'dataset/friendship_data_5000.csv'
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please generate it first.")
        
    df = pd.read_csv(data_path)
    X = df.drop('Friendship_Category', axis=1)
    y = df['Friendship_Category']

    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
        "MLP Neural Network": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42, early_stopping=True)
    }
    
    best_model_name = ""
    best_model = None
    best_f1_score = -1
    
    results = {}
    
    # For ROC curve calculation
    n_classes = len(np.unique(y_encoded))
    y_test_bin = label_binarize(y_test, classes=range(n_classes))

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        # ROC Curve data (approximate for display)
        roc_data = {}
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test_scaled)
            for i in range(n_classes):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
                roc_data[str(i)] = {"fpr": fpr[::5].tolist(), "tpr": tpr[::5].tolist(), "auc": auc(fpr, tpr)} # Downsample for JSON size
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1_Score': f1,
            'Confusion_Matrix': cm,
            'ROC': roc_data
        }
        
        if f1 > best_f1_score:
            best_f1_score = f1
            best_model_name = name
            best_model = model
            
    # Save the metrics to JSON
    with open(os.path.join(models_dir, 'model_metrics.json'), 'w') as f:
        json.dump(results, f)
        
    print(f"\nBest Model Selected: {best_model_name} (F1 Score: {best_f1_score:.4f})")
    
    joblib.dump(best_model, os.path.join(models_dir, 'best_model.pkl'))
    joblib.dump(scaler, os.path.join(models_dir, 'pipeline_scaler.pkl'))
    joblib.dump(label_encoder, os.path.join(models_dir, 'pipeline_encoder.pkl'))
    joblib.dump(imputer, os.path.join(models_dir, 'pipeline_imputer.pkl'))
    
    # Save test set for app.py to generate some visualisations dynamically
    X_test_df = pd.DataFrame(X_test_scaled, columns=X.columns)
    X_test_df['Target'] = y_test
    X_test_df.to_csv(os.path.join(models_dir, 'test_data.csv'), index=False)
    
    print("\nPipeline execution completed successfully!")

if __name__ == '__main__':
    run_ml_pipeline()
