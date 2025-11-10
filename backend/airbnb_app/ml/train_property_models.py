import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# Define paths
DATASET_PATH = os.path.join('..', '..', '..', 'dataset', 'Bengaluru_House_Data.csv')
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# Fix path for Windows
if not os.path.exists(DATASET_PATH):
    DATASET_PATH = os.path.join('dataset', 'Bengaluru_House_Data.csv')

def convert_sqft_to_num(x):
    """Convert sqft string to numeric value"""
    try:
        # Handle ranges (e.g., "1000 - 1500")
        if ' - ' in str(x):
            tokens = str(x).split(' - ')
            return (float(tokens[0]) + float(tokens[1])) / 2
        # Handle simple numbers
        else:
            return float(x)
    except:
        return np.nan

def extract_bhk(size_str):
    """Extract BHK number from size string"""
    try:
        if pd.isna(size_str):
            return np.nan
        # Extract number before 'BHK' or 'Bedroom'
        if 'BHK' in str(size_str):
            return float(str(size_str).split('BHK')[0].strip())
        elif 'Bedroom' in str(size_str):
            return float(str(size_str).split('Bedroom')[0].strip())
        else:
            return np.nan
    except:
        return np.nan

def load_and_preprocess_data():
    """Load and preprocess the Bengaluru House Data dataset"""
    # Load data
    df = pd.read_csv(DATASET_PATH)
    
    # Create clean total_sqft column
    df['total_sqft_clean'] = df['total_sqft'].apply(convert_sqft_to_num)
    
    # Extract BHK from size column
    df['bhk'] = df['size'].apply(extract_bhk)
    
    # Select relevant features
    features = ['location', 'total_sqft_clean', 'bath', 'bhk']
    target = 'price'  # Price in lakhs
    
    # Filter dataframe to only include selected features and target
    df_filtered = df[features + [target]].copy()
    
    # Remove rows with missing values
    df_filtered.dropna(inplace=True)
    
    # Remove extreme outliers (price per sqft between 100 and 50000)
    df_filtered['price_per_sqft'] = df_filtered[target] * 100000 / df_filtered['total_sqft_clean']
    df_filtered = df_filtered[(df_filtered['price_per_sqft'] >= 100) & (df_filtered['price_per_sqft'] <= 50000)]
    
    # Remove extreme total sqft values
    df_filtered = df_filtered[(df_filtered['total_sqft_clean'] >= 300) & (df_filtered['total_sqft_clean'] <= 10000)]
    
    # Remove extreme bhk values
    df_filtered = df_filtered[df_filtered['bhk'] <= 10]
    
    # Separate features and target
    X = df_filtered[features]
    y = df_filtered[target]
    
    print(f"Dataset shape after preprocessing: {X.shape}")
    print(f"Price range: {y.min()} - {y.max()} lakhs")
    
    return X, y

def create_preprocessor():
    """Create preprocessing pipeline"""
    # For this implementation, we'll handle preprocessing manually
    # since we need to encode location and scale numerical features
    return None

def train_models():
    """Train Random Forest and AdaBoost models for property price prediction"""
    # Load and preprocess data
    X, y = load_and_preprocess_data()
    
    # Encode categorical location feature
    le = LabelEncoder()
    X_encoded = X.copy()
    X_encoded['location'] = le.fit_transform(X['location'])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest model with hyperparameter tuning
    rf_model = RandomForestRegressor(random_state=42)
    rf_params = {
        'n_estimators': [100, 150, 200],
        'max_depth': [15, 20, 25],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    rf_grid = GridSearchCV(rf_model, rf_params, cv=3, scoring='r2', n_jobs=-1)
    rf_grid.fit(X_train_scaled, y_train)
    rf_model = rf_grid.best_estimator_
    
    # Train AdaBoost model with better hyperparameter tuning
    # Use similar complexity to Random Forest for better comparison
    ada_model = AdaBoostRegressor(random_state=42)
    ada_params = {
        'estimator': [DecisionTreeRegressor(max_depth=5), DecisionTreeRegressor(max_depth=8), DecisionTreeRegressor(max_depth=15)],
        'n_estimators': [100, 150, 200],
        'learning_rate': [0.05, 0.1, 0.15, 0.2]
    }
    ada_grid = GridSearchCV(ada_model, ada_params, cv=3, scoring='r2', n_jobs=-1)
    ada_grid.fit(X_train_scaled, y_train)
    ada_model = ada_grid.best_estimator_
    
    # Evaluate models
    rf_pred = rf_model.predict(X_test_scaled)
    ada_pred = ada_model.predict(X_test_scaled)
    
    # Calculate metrics
    rf_r2 = r2_score(y_test, rf_pred)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
    
    ada_r2 = r2_score(y_test, ada_pred)
    ada_mae = mean_absolute_error(y_test, ada_pred)
    ada_rmse = np.sqrt(mean_squared_error(y_test, ada_pred))
    
    print("Random Forest Model Performance:")
    print(f"  R² Score: {rf_r2:.4f}")
    print(f"  MAE: {rf_mae:.2f}")
    print(f"  RMSE: {rf_rmse:.2f}")
    
    print("\nAdaBoost Model Performance:")
    print(f"  R² Score: {ada_r2:.4f}")
    print(f"  MAE: {ada_mae:.2f}")
    print(f"  RMSE: {ada_rmse:.2f}")
    
    # Calculate additional metrics for better comparison
    rf_mape = np.mean(np.abs((y_test - rf_pred) / y_test)) * 100
    ada_mape = np.mean(np.abs((y_test - ada_pred) / y_test)) * 100
    
    print(f"\nRandom Forest MAPE: {rf_mape:.2f}%")
    print(f"AdaBoost MAPE: {ada_mape:.2f}%")
    
    print(f"\nRandom Forest Best Parameters: {rf_grid.best_params_}")
    print(f"AdaBoost Best Parameters: {ada_grid.best_params_}")
    
    # Cross-validation scores for better evaluation
    rf_cv_scores = cross_val_score(rf_model, X_train_scaled, y_train, cv=5, scoring='r2')
    ada_cv_scores = cross_val_score(ada_model, X_train_scaled, y_train, cv=5, scoring='r2')
    
    print(f"\nCross-validation R² scores:")
    print(f"  Random Forest: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std() * 2:.4f})")
    print(f"  AdaBoost: {ada_cv_scores.mean():.4f} (+/- {ada_cv_scores.std() * 2:.4f})")
    
    # Save models, scaler, and label encoder
    joblib.dump(rf_model, os.path.join(MODEL_DIR, 'property_model_randomforest.pkl'))
    joblib.dump(ada_model, os.path.join(MODEL_DIR, 'property_model_adaboost.pkl'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'property_scaler.pkl'))
    joblib.dump(le, os.path.join(MODEL_DIR, 'property_location_encoder.pkl'))
    
    # Save feature names for analytics
    feature_names = ['location', 'total_sqft_clean', 'bath', 'bhk']
    joblib.dump(feature_names, os.path.join(MODEL_DIR, 'property_feature_names.pkl'))
    
    # Save feature importance for Random Forest
    rf_feature_importance = rf_model.feature_importances_
    joblib.dump(rf_feature_importance, os.path.join(MODEL_DIR, 'property_rf_feature_importance.pkl'))
    
    print(f"\nRandom Forest Best Parameters: {rf_grid.best_params_}")
    print(f"AdaBoost Best Parameters: {ada_grid.best_params_}")
    
    return rf_model, ada_model, scaler, le

if __name__ == "__main__":
    print("Training property price prediction models...")
    train_models()
    print("Property models trained and saved successfully!")