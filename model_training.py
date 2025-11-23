import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib
import os

# Settings
DATA_PATH = 'data/airbnb_data.csv'
MODEL_PATH = 'models/price_model.pkl'
COLS_PATH = 'models/model_columns.pkl'
CONFIG_PATH = 'models/model_config.pkl'

os.makedirs('models', exist_ok=True)

def clean_currency(x):
    if isinstance(x, str):
        return float(x.replace('$', '').replace(',', ''))
    return float(x)

def train_model():
    """
    Trains the model and returns a status string for the UI.
    """
    print("--- STARTING TRAINING ---")
    if not os.path.exists(DATA_PATH):
        return "Error: No data file found."

    # Load Data
    df = pd.read_csv(DATA_PATH, low_memory=False)
    
    # 1. Normalize Neighborhood
    if 'neighbourhood_cleansed' in df.columns:
        df = df.rename(columns={'neighbourhood_cleansed': 'neighborhood'})
    elif 'neighbourhood' in df.columns:
        df = df.rename(columns={'neighbourhood': 'neighborhood'})

    # 2. Clean Price
    if 'price' in df.columns:
        if df['price'].dtype == 'O':
            df['price'] = df['price'].apply(clean_currency)
        df = df[df['price'] > 0]

    # 3. Smart Feature Selection
    wishlist = [
        'accommodates', 'bathrooms', 'bedrooms', 'beds', 
        'number_of_reviews', 'minimum_nights', 'availability_365', 
        'review_scores_rating'
    ]
    
    # Handle messy bathroom data
    if 'bathrooms' not in df.columns and 'bathrooms_text' in df.columns:
        df['bathrooms'] = df['bathrooms_text'].astype(str).str.extract(r'(\d+(\.\d+)?)')[0].astype(float)

    # Fill NaNs
    for col in wishlist:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Select Active Features
    active_features = [f for f in wishlist if f in df.columns]
    
    if 'neighborhood' in df.columns:
        active_features.insert(0, 'neighborhood')
    if 'room_type' in df.columns:
        active_features.insert(1, 'room_type')

    # Prepare Training Data
    df_model = df[active_features + ['price']].dropna()
    
    # One Hot Encoding
    df_model = pd.get_dummies(df_model, columns=['neighborhood', 'room_type'], drop_first=True)
    
    X = df_model.drop('price', axis=1)
    y = df_model['price']
    
    if len(X) < 10:
        return "Error: Not enough data rows to train."

    # Train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    score = r2_score(y_test, model.predict(X_test))
    
    # Save
    joblib.dump(model, MODEL_PATH)
    joblib.dump(X.columns.tolist(), COLS_PATH)
    joblib.dump(active_features, CONFIG_PATH)
    
    return f"Success! R² Score: {score:.2f}. (Features used: {len(active_features)})"

if __name__ == "__main__":
    print(train_model())