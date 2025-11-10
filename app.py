import os
import pickle
import json
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- 1. Model Loading ---
MODEL_FILENAME = 'knn_pipeline.pkl'
ENCODER_FILENAME = 'label_encoder.pkl'

# Check if model files exist
if not os.path.exists(MODEL_FILENAME) or not os.path.exists(ENCODER_FILENAME):
    print("FATAL ERROR: Model files not found.")
    print(f"Please run 'train_knn_model.py' first to generate '{MODEL_FILENAME}' and '{ENCODER_FILENAME}'.")
    exit()

# Load the trained pipeline and label encoder
try:
    with open(MODEL_FILENAME, 'rb') as f:
        knn_pipeline = pickle.load(f)
    with open(ENCODER_FILENAME, 'rb') as f:
        label_encoder = pickle.load(f)
    print("Model and Label Encoder loaded successfully.")
except Exception as e:
    print(f"Error loading model files: {e}")
    exit()

# --- 2. Flask App Initialization ---
app = Flask(__name__)
# Enable CORS for all routes to allow connection from the frontend (which is likely running on a different port)
CORS(app)


# --- 3. Prediction Function ---
def predict_hair_issue(data):
    """
    Takes a dictionary of features, converts it to a DataFrame, and predicts
    the hair issue using the loaded KNN pipeline.

    Args:
        data (dict): Contains feature values (e.g., Scalp_Moisture, Hair_Type).

    Returns:
        str: The predicted hair issue (e.g., 'Dryness', 'Oiliness', etc.).
    """
    try:
        # Convert the incoming dictionary data into a pandas DataFrame
        # The column names MUST match the features used during training.
        data_df = pd.DataFrame([data])

        # Ensure the columns are in the correct order as expected by the pipeline
        expected_columns = ['Scalp_Moisture', 'Hair_Shine', 'Dandruff_Level', 'Hair_Type', 'Hair_Thickness']
        data_df = data_df[expected_columns]

        # Make the prediction (the pipeline handles scaling and encoding automatically)
        prediction_encoded = knn_pipeline.predict(data_df)

        # Convert the integer prediction back to the original text label (e.g., 0 -> 'Dryness')
        predicted_issue = label_encoder.inverse_transform(prediction_encoded)[0]

        return predicted_issue

    except Exception as e:
        print(f"Prediction Error: {e}")
        return "Prediction Failed"


# --- 4. API Endpoints ---

@app.route('/predict_image', methods=['POST'])
def handle_prediction():
    """
    Receives image analysis data from the frontend and returns the AI diagnosis.
    The frontend is currently simulating the image analysis data.
    """
    try:
        # Get the JSON data from the frontend (simulated image features + hair type/thickness)
        input_data = request.json
        print("Received prediction request with data:", input_data)

        if not input_data:
            return jsonify({"status": "error", "message": "No input data provided."}), 400

        # Run the prediction
        predicted_issue = predict_hair_issue(input_data)

        # Map the predicted issue to a suitable product/recommendation
        # In a real app, this would be a lookup table or a second ML model.
        if predicted_issue == 'Oiliness':
            medication = "Detoxifying Charcoal Shampoo & Lightweight Conditioner"
        elif predicted_issue == 'Dryness':
            medication = "Hydrating Keratin Mask & Leave-in Oil"
        elif predicted_issue == 'Dandruff':
            medication = "Selenium Sulfide Medicated Shampoo"
        else: # Normal
            medication = "Balanced Fortifying Shampoo & Vitamin Supplements"

        return jsonify({
            "status": "success",
            "predicted_issue": predicted_issue,
            "recommended_product": medication
        })

    except Exception as e:
        app.logger.error(f"Error processing /predict_image: {e}")
        return jsonify({
            "status": "error",
            "message": "Internal server error during prediction."
        }), 500


@app.route('/', methods=['GET'])
def index():
    """Simple health check endpoint."""
    return "DermoClinic AI Backend is running."


if __name__ == '__main__':
    # Flask is typically run on port 5000, matching the frontend's fetch URL.
    app.run(host='0.0.0.0', port=5000, debug=True)
