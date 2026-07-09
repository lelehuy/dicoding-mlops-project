import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import joblib

def hyperparameter_tuning():
    # Setup MLflow tracking URI if present in environment
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        print(f"Tracking MLflow to DagsHub/Remote server: {tracking_uri}")
    else:
        print("Using local MLflow 'mlruns' directory for tracking.")
    
    # Set/create experiment
    mlflow.set_experiment("Breast_Cancer_Classification")
    
    # Enable Autologging before run starts (Kriteria basic)
    mlflow.sklearn.autolog()
    
    # Load dataset from the preprocessed CSV inside Membangun_model
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, "namadataset_preprocessing", "breast_cancer_preprocessed.csv")
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        X = df.drop(columns=['target'])
        y = df['target']
        print(f"Loaded dataset from {csv_path}")
    else:
        # Fallback to load from sklearn directly if file is missing
        from sklearn.datasets import load_breast_cancer
        cancer = load_breast_cancer()
        X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
        y = pd.Series(cancer.target)
        print("Loaded dataset from sklearn fallback")
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler for inference deployment
    scaler_path = os.path.join(current_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved locally to {scaler_path}")
    
    # Define hyperparameter grid
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [3, 5, 7],
        'criterion': ['gini', 'entropy']
    }
    
    # Start MLflow parent run for hyperparameter tuning
    with mlflow.start_run(run_name="Hyperparameter_Tuning_Parent") as parent_run:
        print("Starting Hyperparameter Tuning using GridSearchCV with Autolog...")
        
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            cv=3,
            scoring='accuracy',
            n_jobs=-1
        )
        grid_search.fit(X_train_scaled, y_train)
        
        # Retrieve best estimator
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        # Predict on test set
        y_pred = best_model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print("\n--- Best Model Evaluation ---")
        print(f"Best Params: {best_params}")
        print(f"Accuracy   : {acc:.4f}")
        print(f"F1-Score   : {f1:.4f}")
        
        # Save best model locally inside the same directory as this script
        model_local_path = os.path.join(current_dir, "model.joblib")
        joblib.dump(best_model, model_local_path)
        print(f"Best model saved locally to {model_local_path}")
        print(f"Parent Run ID: {parent_run.info.run_id}")

if __name__ == "__main__":
    hyperparameter_tuning()
