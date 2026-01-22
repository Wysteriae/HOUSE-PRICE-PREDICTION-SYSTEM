import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import os

from sklearn.datasets import fetch_openml

def build_model():
    # Load dataset
    print("Loading dataset from OpenML...")
    housing = fetch_openml(name="house_prices", as_frame=True, version=1)
    df = housing.frame

    # Features selected (6 from the 9 recommended)
    # The OpenML dataset uses the following names:
    # OverallQual, GrLivArea, TotalBsmtSF, GarageCars, FullBath, YearBuilt
    features = ['OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'FullBath', 'YearBuilt']
    target = 'SalePrice'

    # Filter data
    # Note: Column names might vary slightly between sources, checking the common ones
    # AmesHousing.csv uses spaces usually, or underscores. Let's adjust based on the source.
    # Looking at the Selva datasets source, it usually matches Kaggle names but sometimes has spaces.
    
    # Let's check columns and map them to the requirement names
    # Requirement: OverallQual, GrLivArea, TotalBsmtSF, GarageCars, BedroomAbvGr, FullBath, YearBuilt, Neighborhood
    
    final_features = features
    X = df[final_features]
    y = df[target]

    # Preprocessing
    # 1. Handling missing values
    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(X)

    # 2. Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Feature Scaling (REQUIRED for SVM/SVR)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

    # 4. Training (SVR)
    print("Training SVR model...")
    model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
    model.fit(X_train_scaled, y_train_scaled)

    # 5. Evaluation
    y_pred_scaled = model.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Evaluation:")
    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.2f}")

    # Save the model and scalers
    # We need the scalers and imputer for the web app too!
    model_data = {
        'model': model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'imputer': imputer,
        'features': final_features
    }
    
    save_path = os.path.join(os.path.dirname(__file__), 'house_price_model.pkl')
    joblib.dump(model_data, save_path)
    print(f"\nModel saved to {save_path}")

if __name__ == "__main__":
    build_model()
