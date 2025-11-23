import pandas as pd
import numpy as np

def clean_currency(x):
    """Robust currency cleaner."""
    if pd.isna(x):
        return 0.0
    if isinstance(x, (int, float)):
        return float(x)
    clean_str = str(x).replace('$', '').replace(',', '').strip()
    try:
        return float(clean_str)
    except ValueError:
        return 0.0

def load_and_clean_data(filepath):
    """Loads and cleans data with VERBOSE debugging."""
    try:
        print(f"--- LOADING DATA FROM: {filepath} ---")
        df = pd.read_csv(filepath, low_memory=False)
        print(f"Initial Columns Found: {list(df.columns)}")
        
        # 1. Standardize Neighborhood
        if 'neighbourhood_cleansed' in df.columns:
            df = df.rename(columns={'neighbourhood_cleansed': 'neighborhood'})
        elif 'neighbourhood' in df.columns:
            df = df.rename(columns={'neighbourhood': 'neighborhood'})
        else:
            print("WARNING: No 'neighborhood' or 'neighbourhood_cleansed' column found!")

        # 2. Standardize Price
        if 'price' in df.columns:
            df['price'] = df['price'].apply(clean_currency)
            df = df[df['price'] > 0]
        else:
            print("ERROR: 'price' column missing!")

        # 3. Handle Ratings
        if 'review_scores_rating' not in df.columns:
            print("NOTE: 'review_scores_rating' not found (normal for Summary data). Filling with NaN.")
            df['review_scores_rating'] = np.nan 
        else:
            df['review_scores_rating'] = pd.to_numeric(df['review_scores_rating'], errors='coerce')

        # 4. Handle Reviews
        if 'number_of_reviews' in df.columns:
            df['number_of_reviews'] = df['number_of_reviews'].fillna(0).astype(int)
            
        print(f"SUCCESS: Loaded {len(df)} rows.")
        return df

    except Exception as e:
        print(f"CRITICAL ERROR in data_processing: {e}")
        return pd.DataFrame()

def get_market_metrics(df):
    if df.empty:
        return {'total_listings': 0, 'avg_price': 0, 'top_neighborhood': 'N/A', 'avg_rating': 'N/A'}
    
    metrics = {
        'total_listings': len(df),
        'avg_price': round(df['price'].mean(), 2) if 'price' in df.columns else 0,
        'top_neighborhood': 'N/A',
        'avg_rating': 'N/A'
    }

    if 'neighborhood' in df.columns and not df['neighborhood'].isnull().all():
        metrics['top_neighborhood'] = df['neighborhood'].mode()[0]

    if 'review_scores_rating' in df.columns and df['review_scores_rating'].notna().any():
        metrics['avg_rating'] = round(df['review_scores_rating'].mean(), 2)
        
    return metrics