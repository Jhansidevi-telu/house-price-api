from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return "House Price Prediction API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Extract input features
    area = data['area']
    bedrooms = data['bedrooms']
    bathrooms = data['bathrooms']

    # Convert to array
    features = np.array([[area, bedrooms, bathrooms]])

    # Prediction
    prediction = model.predict(features)[0]

    return jsonify({
        "predicted_price": round(float(prediction), 2)
    })

if __name__ == '__main__':
    app.run(debug=True)