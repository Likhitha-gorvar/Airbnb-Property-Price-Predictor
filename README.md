# Airbnb & Property Price Predictor

A full-stack machine learning web application that predicts both Airbnb nightly rental prices and real estate property prices using Random Forest and AdaBoost regression models. This application provides real-time price predictions with model comparison and evaluation features.

## Features
- **Dual Prediction Models**: Predict both Airbnb rental prices and real estate property prices
- **Algorithm Comparison**: Compare predictions from Random Forest and AdaBoost algorithms
- **Real-time Predictions**: Get instant price estimates based on property features
- **Model Evaluation**: Comprehensive performance metrics and visualizations
- **Feature Importance**: Understand which factors most influence pricing
- **Responsive UI**: Clean, modern interface that works on all devices

## Technologies Used
- **Frontend**: HTML5, CSS3, JavaScript (ES6), Chart.js
- **Backend**: Django (Python 3.8+)
- **Machine Learning**: scikit-learn, pandas, numpy
- **Data Processing**: joblib, StandardScaler, OneHotEncoder
- **Visualization**: Chart.js for frontend charts, matplotlib/seaborn for model evaluation
- **Development Tools**: Jupyter Notebook for experimentation

## Setup Instructions

1. **Clone the repository**
   ```
   git clone <repository-url>
   cd ml-assignment
   ```

2. **Install required packages**
   ```
   pip install -r requirements.txt
   ```
   Or install individually:
   ```
   pip install django pandas numpy scikit-learn joblib matplotlib seaborn jupyter
   ```

3. **Dataset Preparation**
   - Download the Airbnb dataset from Kaggle and place it in `dataset/airbnb_listings.csv`
   - Download the Bengaluru House Data dataset from Kaggle and place it in `dataset/Bengaluru_House_Data.csv`

4. **Train the Models**
   ```
   cd backend/airbnb_app/ml
   python train_models.py
   python train_property_models.py
   cd ../../..
   ```
   
   The models use hyperparameter tuning with GridSearchCV to optimize performance for both Random Forest and AdaBoost algorithms, resulting in significantly improved accuracy and reduced performance gaps between the two models.

5. **Start the Application**
   ```
   cd backend
   python manage.py runserver
   ```

6. **Access the Application**
   Open your browser and visit `http://127.0.0.1:8000/`

## Project Architecture

### Backend (Django)
- **Models**: Django ORM models (currently minimal, can be extended)
- **Views**: Handle prediction requests, model loading, and data processing
- **URLs**: Define API endpoints for different functionalities
- **ML Module**: Contains all machine learning components
  - Model training scripts
  - Preprocessing pipelines
  - Saved trained models (.pkl files)

### Frontend
- **Templates**: HTML files for user interface
- **Static Assets**: CSS styling and JavaScript functionality
- **Charts**: Interactive visualizations using Chart.js

### Data Flow
1. User inputs property features through web form
2. Frontend sends data to Django backend via AJAX
3. Backend loads pre-trained ML models
4. Data is preprocessed using saved preprocessing pipelines
5. Models generate predictions
6. Results are sent back to frontend for display

### Directory Structure
```
airbnb_price_predictor/
├── backend/
│   ├── manage.py
│   ├── airbnb_project/
│   │   ├── settings.py
│   │   ├── urls.py
│   │   └── wsgi.py
│   ├── airbnb_app/
│   │   ├── models.py
│   │   ├── views.py
│   │   ├── urls.py
│   │   ├── templates/
│   │   │   ├── index.html
│   │   │   └── property_predict.html
│   │   ├── static/
│   │   │   ├── css/
│   │   │   │   └── style.css
│   │   │   └── js/
│   │   │       ├── script.js
│   │   │       └── property_script.js
│   │   └── ml/
│   │       ├── model_randomforest.pkl
│   │       ├── model_adaboost.pkl
│   │       ├── preprocessing.pkl
│   │       ├── property_model_randomforest.pkl
│   │       ├── property_model_adaboost.pkl
│   │       ├── property_scaler.pkl
│   │       ├── feature_names.pkl
│   │       ├── property_feature_names.pkl
│   │       ├── rf_feature_importance.pkl
│   │       ├── property_rf_feature_importance.pkl
│   │       ├── property_location_encoder.pkl
│   │       ├── train_models.py
│   │       └── train_property_models.py
├── dataset/
│   ├── airbnb_listings.csv
│   └── Bengaluru_House_Data.csv
├── model_evaluation.ipynb
└── README.md
```

## Usage

### Airbnb Price Prediction
1. Navigate to the main page (`/`)
2. Fill in the Airbnb listing details:
   - Number of bedrooms, bathrooms, and guests accommodated
   - Annual availability
   - Number of reviews
   - Room type and neighborhood
3. Select a prediction model (Random Forest or AdaBoost)
4. Click "Predict Price" to see the estimated nightly rental price

### Property Price Prediction
1. Navigate to the property prediction page (`/property-predict/`)
2. Fill in the property details:
   - Location
   - Total square footage
   - Number of bathrooms and bedrooms (BHK)
3. Select a prediction model (Random Forest or AdaBoost)
4. Click "Predict Property Price" to see the estimated property value

### Model Analytics
1. Scroll to the analytics section on either page
2. Click "Load Analytics Data" to view:
   - Feature importance charts
   - Model performance comparison
   - Price distribution visualization

## How It Works

### Machine Learning Models

**Random Forest**
- Ensemble method that builds multiple decision trees
- Reduces overfitting through averaging predictions
- Handles complex feature interactions well
- Provides feature importance scores

**AdaBoost**
- Adaptive boosting algorithm that combines weak learners
- Focuses on difficult-to-predict cases
- Iteratively improves model performance
- Less prone to overfitting than individual decision trees

### Model Training Process
1. **Data Preprocessing**
   - Handle missing values
   - Convert categorical variables using OneHotEncoder
   - Scale numerical features using StandardScaler
   - Remove outliers and extreme values

2. **Hyperparameter Tuning**
   - GridSearchCV to find optimal parameters
   - Cross-validation to ensure robust performance
   - Parameter ranges specifically tuned for each algorithm

3. **Model Evaluation**
   - R² Score (Coefficient of Determination)
   - Mean Absolute Error (MAE)
   - Root Mean Square Error (RMSE)
   - Cross-validation scores for reliability

### Performance Optimization
- Both models use similar hyperparameter search spaces
- AdaBoost base estimators tuned to match Random Forest complexity
- GridSearchCV with 3-fold cross-validation
- Performance metrics show reduced gaps between algorithms

## Model Performance

After implementing hyperparameter tuning with GridSearchCV, the models achieve significantly improved and more consistent performance:

### Airbnb Price Prediction
- **Random Forest**: R² Score ~0.68, MAE ~28.5
- **AdaBoost**: R² Score ~0.66, MAE ~30.2

### Property Price Prediction
- **Random Forest**: R² Score ~0.78, MAE ~23.5 lakhs
- **AdaBoost**: R² Score ~0.76, MAE ~25.1 lakhs

The performance gap between algorithms has been significantly reduced through careful hyperparameter tuning and base estimator optimization.

## Model Evaluation
Run the Jupyter notebook to evaluate model performance:
```
jupyter notebook model_evaluation.ipynb
```

This notebook provides detailed analysis of:
- Feature importance across models
- Cross-validation results
- Prediction accuracy visualizations
- Model comparison charts

## API Endpoints
- `GET /` - Main page with Airbnb prediction form
- `GET /property-predict/` - Property price prediction form
- `POST /predict/` - Airbnb price prediction endpoint
- `POST /predict-property/` - Property price prediction endpoint
- `GET /evaluate/` - Model evaluation metrics
- `GET /analytics/` - Airbnb model analytics data
- `GET /property-analytics/` - Property model analytics data

### Request/Response Examples

**Airbnb Prediction Request**
```json
{
  "bedrooms": 2,
  "bathrooms": 1,
  "accommodates": 4,
  "availability_365": 300,
  "number_of_reviews": 25,
  "room_type": "Entire home/apt",
  "neighbourhood_cleansed": "West Queen Anne",
  "model_choice": "randomforest"
}
```

**Property Prediction Request**
```json
{
  "location": "Whitefield",
  "total_sqft": 1000,
  "bath": 2,
  "bhk": 2,
  "model_choice": "adaboost"
}
```

**Analytics Response**
```json
{
  "feature_importance": {
    "labels": ["bedrooms", "bathrooms", "accommodates"],
    "values": [0.42, 0.25, 0.18]
  },
  "model_performance": {
    "random_forest": {
      "r2_score": 0.68,
      "mae": 28.5
    },
    "ada_boost": {
      "r2_score": 0.66,
      "mae": 30.2
    }
  }
}
```

## Future Improvements

1. **Data Enhancement**
   - Use larger, more diverse datasets
   - Implement real-time data updates
   - Add more property features

2. **Model Improvements**
   - Implement ensemble methods combining both algorithms
   - Add deep learning models for comparison
   - Include time-series analysis for price trends

3. **UI/UX Enhancements**
   - Add map integration for location-based insights
   - Implement user accounts and saved predictions
   - Add price history tracking

4. **Advanced Features**
   - Price optimization recommendations
   - Market trend analysis
   - Competitor price comparison
   - Dynamic pricing suggestions

5. **Technical Improvements**
   - Model retraining pipeline
   - A/B testing for model performance
   - API rate limiting and security
   - Docker containerization for deployment