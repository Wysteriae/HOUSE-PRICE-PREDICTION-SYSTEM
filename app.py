from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model and preprocessing tools
model_path = os.path.join(os.path.dirname(__file__), 'model', 'house_price_model.pkl')
model_data = joblib.load(model_path)

model = model_data['model']
scaler_X = model_data['scaler_X']
scaler_y = model_data['scaler_y']
imputer = model_data['imputer']
features = model_data['features']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        data = [float(request.form.get(f)) for f in features]
        
        # Preprocess
        input_data = np.array(data).reshape(1, -1)
        input_data = imputer.transform(input_data)
        input_data_scaled = scaler_X.transform(input_data)
        
        # Predict
        prediction_scaled = model.predict(input_data_scaled)
        prediction = scaler_y.inverse_transform(prediction_scaled.reshape(-1, 1)).flatten()[0]
        
        return jsonify({
            'status': 'success',
            'prediction': f"{prediction:,.2f}",
            'value': float(prediction)
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)
