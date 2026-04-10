# ============================================================
#   Flask Backend – House Price Prediction
#   Run: python app.py
#   Then open: http://localhost:5000
# ============================================================

from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import os, warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, static_folder='.')

# ─── Train model on startup ───────────────────────────────────────────────────
print("[INFO] Loading dataset and training model...")

df = pd.read_csv("mumbai_housing_prices.csv")
df.dropna(inplace=True)

le = LabelEncoder()
df['Area_Encoded'] = le.fit_transform(df['Area'])
area_mapping = dict(zip(le.classes_, le.transform(le.classes_).tolist()))

FEATURES = ['Area_Encoded', 'Year', 'Size_sqm', 'Bedrooms', 'Price_per_sqm_Local']
TARGET   = 'Total_Price_Local'

X = df[FEATURES]
y = df[TARGET]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

print(f"[INFO] Model trained. Areas available: {list(area_mapping.keys())}")

# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the HTML frontend."""
    return send_from_directory('.', 'house_price_predictor.html')

@app.route('/api/areas', methods=['GET'])
def get_areas():
    """Return available areas for the frontend dropdown."""
    return jsonify({'areas': list(area_mapping.keys())})

@app.route('/api/predict', methods=['POST'])
def predict():
    """Receive input JSON, run Random Forest, return predicted price."""
    try:
        data = request.get_json()

        area_name = data.get('area')
        year      = int(data.get('year'))
        size_sqm  = int(data.get('size_sqm'))
        bedrooms  = int(data.get('bedrooms'))
        ppsm      = int(data.get('price_per_sqm'))

        if area_name not in area_mapping:
            return jsonify({'error': f"Unknown area '{area_name}'"}), 400

        area_code    = area_mapping[area_name]
        raw_input    = np.array([[area_code, year, size_sqm, bedrooms, ppsm]])
        scaled_input = scaler.transform(raw_input)
        prediction   = float(model.predict(scaled_input)[0])

        return jsonify({
            'predicted_price': round(prediction),
            'predicted_crore': round(prediction / 1e7, 3),
            'area': area_name,
            'year': year,
            'size_sqm': size_sqm,
            'bedrooms': bedrooms,
            'price_per_sqm': ppsm
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ─── Run ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("[INFO] Server starting at http://localhost:5000")
    print("[INFO] Open your browser and go to http://localhost:5000")
    app.run(debug=True, port=5000)
