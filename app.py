from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Load your model (make sure the .h5 file is in the same folder as app.py)
model = tf.keras.models.load_model('face_emotionModel.h5')

# Emotion labels
emotion_labels = ["Angry", "Disgust", "Afraid", "Happy", "Sad", "Surprise", "Neutral"]

@app.route('/')
def index():
    return render_template('index.html')  # Your frontend page

@app.route('/', methods=['POST'])
def predict_emotion():
    if 'image' not in request.files:
        return jsonify({"Error": "No image uploaded"}), 400

    file = request.files['image']

    # Open the image
    img = Image.open(file).convert('L')  # convert to grayscale if needed
    img = img.resize((48, 48))  # resize to model input
    img_array = img_to_array(img)
    img_array = img_array.reshape(1, 48, 48, 1)
    img_array = img_array / 255.0  # normalize

    # Predict emotion
    prediction = model.predict(img_array)
    predicted_emotion = emotion_labels[np.argmax(prediction)]

    # Friendly message mapping
    messages = {
        "Sad": "You are sad, why are you sad?",
        "Happy": "You are happy, what made you happy?",
        "Angry": "You are angry, what happened?",
        "Surprise": "You look surprised, what shocked you?",
        "Neutral": "You seem neutral, how are you feeling?",
        "Afraid": "You look scared, what are you afraid of?",
        "Disgust": "You look disgusted, what’s bothering you?"
    }

    # Get message or fallback
    message = messages.get(predicted_emotion, f"You seem {predicted_emotion.lower()}.")

    return jsonify({"Message": message})

if __name__ == '__main__':
    # Run Flask app
    app.run(debug=False)
