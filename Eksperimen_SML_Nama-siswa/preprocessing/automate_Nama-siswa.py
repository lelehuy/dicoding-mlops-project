import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import joblib

def automate_preprocessing():
    print("Starting automated data preprocessing...")
    # Load raw dataset from sklearn
    cancer = load_breast_cancer()
    X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y = pd.Series(cancer.target)
    
    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit StandardScaler on training features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    
    # Combine features and label
    df_prep = X_train_scaled.copy()
    df_prep['target'] = y_train.values
    
    # Save the output preprocessed dataset
    os.makedirs("namadataset_preprocessing", exist_ok=True)
    prep_path = "namadataset_preprocessing/breast_cancer_preprocessed.csv"
    df_prep.to_csv(prep_path, index=False)
    print(f"Preprocessed dataset saved to {prep_path}")
    
    # Save the fitted scaler inside the modelling folder
    os.makedirs("../../Membangun_model", exist_ok=True)
    scaler_path = "../../Membangun_model/scaler.joblib"
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")

if __name__ == "__main__":
    automate_preprocessing()
