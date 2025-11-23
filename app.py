import os
from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
import joblib
from utils import visualizations, data_processing
# Import the training function directly
import model_training

app = Flask(__name__)
app.secret_key = 'secret_key_for_flash_messages'

# Configuration
UPLOAD_FOLDER = 'data'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# We save ALL uploads to this specific path so the rest of the app knows where to find it
DATA_PATH = os.path.join(UPLOAD_FOLDER, 'airbnb_data.csv')
MODEL_PATH = 'models/price_model.pkl'
COLS_PATH = 'models/model_columns.pkl'
CONFIG_PATH = 'models/model_config.pkl'

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # --- 1. HANDLE FILE UPLOAD ---
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        
        if file:
            # Save file as standard name 'airbnb_data.csv' regardless of input name
            # This ensures the analytics and model always know where to look
            try:
                if os.path.exists(DATA_PATH):
                    os.remove(DATA_PATH) # Remove old file
                file.save(DATA_PATH)
                
                # Check file size to give user feedback
                size_mb = os.path.getsize(DATA_PATH) / (1024 * 1024)
                if size_mb < 5:
                    flash(f"Uploaded '{file.filename}' ({size_mb:.2f} MB). Warning: This looks like a Summary file. Ratings may be missing.")
                else:
                    flash(f"Success! Uploaded '{file.filename}' ({size_mb:.2f} MB). Detailed dataset detected.")
            except Exception as e:
                flash(f"Error saving file: {str(e)}")
                
            return redirect(url_for('index'))

    # --- 2. LOAD DASHBOARD METRICS ---
    if os.path.exists(DATA_PATH):
        df = data_processing.load_and_clean_data(DATA_PATH)
        metrics = data_processing.get_market_metrics(df)
        model_exists = os.path.exists(MODEL_PATH)
    else:
        metrics = {}
        model_exists = False
    
    return render_template('index.html', metrics=metrics, model_exists=model_exists)

@app.route('/train', methods=['POST'])
def train():
    """Route to trigger model training from the UI"""
    if not os.path.exists(DATA_PATH):
        flash("Error: No data found. Please upload a CSV file first.")
        return redirect(url_for('index'))

    try:
        # Run the training logic
        result_message = model_training.train_model()
        flash(f"Training Complete: {result_message}")
    except Exception as e:
        flash(f"Training Failed: {str(e)}")

    return redirect(url_for('index'))

@app.route('/analytics')
def analytics():
    if not os.path.exists(DATA_PATH):
        flash("Please upload data first.")
        return redirect(url_for('index'))
    
    df = data_processing.load_and_clean_data(DATA_PATH)
    
    return render_template('analytics.html', 
                           price_dist=visualizations.create_price_dist(df), 
                           neighborhood_plot=visualizations.create_neighborhood_price(df),
                           room_type_plot=visualizations.create_room_type_pie(df),
                           map_html=visualizations.create_map(df))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    if request.method == 'POST':
        try:
            if not os.path.exists(MODEL_PATH):
                return "Error: Model not found. Please go to Dashboard and click 'Train Model'."

            model = joblib.load(MODEL_PATH)
            model_cols = joblib.load(COLS_PATH)
            
            # Load active features config if available
            if os.path.exists(CONFIG_PATH):
                active_features = joblib.load(CONFIG_PATH)
            else:
                # Fallback for older models
                active_features = [c for c in model_cols if 'neighborhood_' not in c and 'room_type_' not in c]

            # Gather inputs safely
            input_payload = {}
            
            # Map form fields to possible model features
            form_map = {
                'accommodates': float(request.form.get('accommodates', 0)),
                'bedrooms': float(request.form.get('bedrooms', 0)),
                'beds': float(request.form.get('beds', 0)),
                'bathrooms': float(request.form.get('bathrooms', 0)),
                'number_of_reviews': int(request.form.get('number_of_reviews', 0)),
                'review_scores_rating': float(request.form.get('rating', 0)),
                'minimum_nights': int(request.form.get('minimum_nights', 1)),
                'availability_365': int(request.form.get('availability_365', 0))
            }

            # Only pass data that the model was actually trained on
            for feature in active_features:
                if feature in form_map:
                    input_payload[feature] = form_map[feature]
            
            input_df = pd.DataFrame([input_payload])
            
            # Handle Categoricals
            nbhd = request.form.get('neighborhood')
            rtype = request.form.get('room_type')
            
            # Init all dummy cols to 0
            for col in model_cols:
                if col not in input_df.columns:
                    input_df[col] = 0
            
            if f'neighborhood_{nbhd}' in input_df.columns:
                input_df[f'neighborhood_{nbhd}'] = 1
            if f'room_type_{rtype}' in input_df.columns:
                input_df[f'room_type_{rtype}'] = 1
                
            input_df = input_df[model_cols]
            prediction = round(model.predict(input_df)[0], 2)
            
        except Exception as e:
            print(f"Prediction Error: {e}")
            prediction = "Error"
        
    return render_template('predict.html', prediction=prediction)

@app.route('/insights')
def insights():
    return render_template('insights.html')

if __name__ == '__main__':
    app.run(debug=True)