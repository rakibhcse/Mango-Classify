from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)

# Load trained model
MODEL_PATH = "image_final3.h5"   # your new model
model = load_model(MODEL_PATH, compile=False)

# Get model input shape
input_h, input_w = model.input_shape[1], model.input_shape[2]

# CLASS ORDER must match exactly your training result:
# {'Amrapali': 0, 'Fazli': 1, 'Khirsapat': 2, 'Lakshmanbhog': 3, 'Langra': 4, 'Not Mango': 5}
class_names = [
    'Amrapali',
    'Fazli',
    'Khirsapat',
    'Lakshmanbhog',
    'Langra',
    'Not Mango'   # <-- EXACT match
]

THRESHOLD = 0.40  # Confidence threshold for Not Mango detection


@app.route('/')
def home():
    return render_template('u.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded!"})

    file = request.files['file']

    # Save uploaded file in static folder
    if not os.path.exists("static"):
        os.makedirs("static")

    filepath = "static/" + file.filename
    file.save(filepath)

    # Load & preprocess image
    img = Image.open(filepath).convert("RGB")
    img = img.resize((input_w, input_h))

    img_array = np.array(img, dtype=np.float32)
    img_array = preprocess_input(img_array)  # MobileNetV2 preprocess
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_array)
    class_index = int(np.argmax(preds))
    confidence = float(np.max(preds))

    # Threshold rule
    if confidence < THRESHOLD:
        result = "Not Mango"
    else:
        result = class_names[class_index]

    # Return JSON to UI
    return jsonify({
        "class_name": result,
        "confidence": f"{confidence * 100:.2f}%",
        "image_url": filepath
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
