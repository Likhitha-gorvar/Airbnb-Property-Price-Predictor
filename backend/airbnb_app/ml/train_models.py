import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# Define paths
DATASET_PATH = os.path.join('..', '..', '..', 'dataset', 'listings.csv')
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

def load_and_preprocess_data():
    """Load and preprocess the Airbnb dataset"""
    # Load data
    df = pd.read_csv(DATASET_PATH)
    
    # Select relevant features
    features = ['bedrooms', 'bathrooms', 'accommodates', 'availability_365', 
                'number_of_reviews', 'room_type', 'neighbourhood_cleansed']
    target = 'price'
    
    # Filter dataframe to only include selected features and target
    df_filtered = df[features + [target]].copy()
    
    # Handle missing values
    df_filtered['number_of_reviews'].fillna(df_filtered['number_of_reviews'].median(), inplace=True)
    
    # Convert price to numeric (remove $ sign if present)
    df_filtered[target] = df_filtered[target].astype(str).str.replace('$', '').str.replace(',', '')
    df_filtered[target] = pd.to_numeric(df_filtered[target], errors='coerce')
    
    # Remove rows with missing price
    df_filtered.dropna(subset=[target], inplace=True)
    
    # Also remove rows with missing critical features
    df_filtered.dropna(subset=['bedrooms', 'bathrooms', 'accommodates'], inplace=True)
    
    # Separate features and target
    X = df_filtered[features]
    y = df_filtered[target]
    
    return X, y

def create_preprocessor():
    """Create preprocessing pipeline"""
    # Define numerical and categorical features
    numerical_features = ['bedrooms', 'bathrooms', 'accommodates', 'availability_365', 'number_of_reviews']
    categorical_features = ['room_type', 'neighbourhood_cleansed']
    
    # Preprocessing for numerical data
    numerical_transformer = StandardScaler()
    
    # Preprocessing for categorical data
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')
    
    # Bundle preprocessing for numerical and categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

def train_models():
    """Train Random Forest and AdaBoost models"""
    # Load and preprocess data
    X, y = load_and_preprocess_data()
    
    # Define numerical and categorical features
    numerical_features = ['bedrooms', 'bathrooms', 'accommodates', 'availability_365', 'number_of_reviews']
    categorical_features = ['room_type', 'neighbourhood_cleansed']
    
    # Create preprocessing pipeline
    preprocessor = create_preprocessor()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocess data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Train Random Forest model with hyperparameter tuning
    rf_model = RandomForestRegressor(random_state=42)
    rf_params = {
        'n_estimators': [100, 150, 200],
        'max_depth': [10, 15, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    rf_grid = GridSearchCV(rf_model, rf_params, cv=3, scoring='r2', n_jobs=-1)
    rf_grid.fit(X_train_processed, y_train)
    rf_model = rf_grid.best_estimator_
    
    # Train AdaBoost model with better hyperparameter tuning
    # Use similar complexity to Random Forest for better comparison
    ada_model = AdaBoostRegressor(random_state=42)
    ada_params = {
        'estimator': [DecisionTreeRegressor(max_depth=3), DecisionTreeRegressor(max_depth=5), DecisionTreeRegressor(max_depth=10)],
        'n_estimators': [100, 150, 200],
        'learning_rate': [0.05, 0.1, 0.15, 0.2]
    }
    ada_grid = GridSearchCV(ada_model, ada_params, cv=3, scoring='r2', n_jobs=-1)
    ada_grid.fit(X_train_processed, y_train)
    ada_model = ada_grid.best_estimator_
    
    # Save models and preprocessor
    joblib.dump(rf_model, os.path.join(MODEL_DIR, 'model_randomforest.pkl'))
    joblib.dump(ada_model, os.path.join(MODEL_DIR, 'model_adaboost.pkl'))
    joblib.dump(preprocessor, os.path.join(MODEL_DIR, 'preprocessing.pkl'))
    
    # Save feature names for analytics
    feature_names = numerical_features + categorical_features
    joblib.dump(feature_names, os.path.join(MODEL_DIR, 'feature_names.pkl'))
    
    # Save feature importance for Random Forest
    rf_feature_importance = rf_model.feature_importances_
    joblib.dump(rf_feature_importance, os.path.join(MODEL_DIR, 'rf_feature_importance.pkl'))
    
    # Evaluate models with multiple metrics
    rf_pred = rf_model.predict(X_test_processed)
    ada_pred = ada_model.predict(X_test_processed)
    
    # Calculate metrics for Random Forest
    rf_r2 = r2_score(y_test, rf_pred)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
    
    # Calculate metrics for AdaBoost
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
    rf_cv_scores = cross_val_score(rf_model, X_train_processed, y_train, cv=5, scoring='r2')
    ada_cv_scores = cross_val_score(ada_model, X_train_processed, y_train, cv=5, scoring='r2')
    
    print(f"\nCross-validation R² scores:")
    print(f"  Random Forest: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std() * 2:.4f})")
    print(f"  AdaBoost: {ada_cv_scores.mean():.4f} (+/- {ada_cv_scores.std() * 2:.4f})")
    
    return rf_model, ada_model, preprocessor

if __name__ == "__main__":
    print("Training models...")
    train_models()
    print("Models trained and saved successfully!")