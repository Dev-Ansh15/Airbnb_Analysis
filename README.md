# 🏠 Airbnb Data Analysis & Price Prediction System

Welcome to the Airbnb Analytics & Pricing Engine! This is a robust, full-stack data analytics application built with Flask and Machine Learning. It allows hosts and investors to upload raw market data, visualize trends instantly, and train an AI model to predict optimal listing prices.

Stop guessing your nightly rate. Let the market data decide! 🚀

---

## 📂 Project Structure

The project follows a modular Flask architecture, separating the web interface, data processing logic, and machine learning pipeline.

```bash
airbnb-analysis/
├── app.py                  # Main Flask Application Controller
├── model_training.py       # ML Pipeline (Random Forest Training Logic)
├── requirements.txt        # Project Dependencies
├── data/                   # Storage for uploaded CSV files
│   └── airbnb_data.csv     # The current active dataset
├── models/                 # Saved ML Artifacts
│   ├── price_model.pkl     # Trained Random Forest Model
│   ├── model_columns.pkl   # Expected feature columns
│   └── model_config.pkl    # Active feature configuration
├── static/
│   └── css/
│       └── style.css       # Custom styling
├── templates/              # HTML Frontend
│   ├── base.html           # Master layout
│   ├── index.html          # Dashboard & Upload Interface
│   ├── analytics.html      # Visualizations (Plotly/Folium)
│   ├── predict.html        # AI Price Prediction Form
│   └── insights.html       # Static tips for hosts
└── utils/                  # Utility Modules
    ├── data_processing.py  # Robust CSV cleaning & parsing
    └── visualizations.py   # Chart generation logic
```

---

## ⚙️ Setup and Installation

Follow these steps to deploy the application locally.

### 1. Prerequisites

Ensure you have the following installed:

* **Python 3.8+**
* **PIP** (Python Package Installer)

### 2. Environment Setup

**Clone or Create the Project Directory:**
```bash
mkdir airbnb-analysis
cd airbnb-analysis
```

**Create and Activate Virtual Environment:**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

**Install Dependencies:**
```bash
pip install -r requirements.txt
```

### 3. Launch Application

**Start the Flask Server:**
```bash
python app.py
```

**Access the Dashboard:**
Open your browser and go to `http://127.0.0.1:5000/`.

---

## 🧩 How It Works (Usage)

This system transforms raw Airbnb CSV data into strategic business intelligence using a 4-step pipeline.

**Data Ingestion:**

Go to the Dashboard.

Upload a CSV file (supports any filename).

Tip: The system accepts both "Summary" files (small) and "Detailed" files (large) automatically.

**Automatic Cleaning:**

The `utils/data_processing.py` module scans the file.

It normalizes column names, cleans currency symbols (e.g., $1,200.00 -> 1200.0), and handles missing values safely.

**Visualization:**

Visit the Analytics page to see Price Ranges by Room Type, Top Neighborhoods, and an Interactive Map.

**AI Training & Prediction:**

Click the "▶ Train New Model" button on the Dashboard.

The system trains a Random Forest Regressor on your specific city's data.

Go to Price Predictor, enter your property details (Beds, Neighborhood, Reviews), and get a recommended price.

---

## 📊 Data Source Guide

This application is designed to work with public data from Inside Airbnb.

**Source:** [Inside Airbnb - Get the Data](http://insideairbnb.com/get-the-data.html)

**Recommended File:** `listings.csv.gz` (Detailed Listings Data). Unzip this file before uploading.

**Compatible File:** `listings.csv` (Summary Data). Works for basic analysis but lacks Rating/Review features.

**Note:** The system uses "Smart Feature Selection" to adapt the AI model based on which columns exist in your uploaded file.

---

## 🛠 Technical Stack

* **Backend:** Python, Flask
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (Random Forest)
* **Visualization:** Plotly (Interactive Charts), Folium (Maps)
* **Frontend:** Bootstrap 5, Jinja2, CSS

---

## 🛑 Shutting Down

To stop the server, press **Ctrl+C** in the terminal where `app.py` is running.
