from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Load your trained model (make sure the file is in the same folder)
MODEL_PATH = 'face_emotionModel.h5'
model = tf.keras.models.load_model(MODEL_PATH)

# Emotion labels (same order as your model's output)
emotion_labels = ['Angry', 'Disgust', 'Afraid', 'Happy', 'Sad', 'Surprise', 'Neutral']

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Save uploaded file temporarily
        upload_path = os.path.join('uploads', file.filename)
        os.makedirs('uploads', exist_ok=True)
        file.save(upload_path)

        # Process image for prediction
        img = image.load_img(upload_path, target_size=(48, 48), color_mode="grayscale")
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        # Make prediction
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        predicted_emotion = emotion_labels[predicted_index]

        # Return message instead of just JSON
        response_message = f"You are {predicted_emotion.lower()}, why are you {predicted_emotion.lower()}?"
        
        # Optionally, delete uploaded file to save space
        os.remove(upload_path)

        return jsonify({'message': response_message})

    return render_template('index.html')  # Your HTML frontend

if __name__ == '__main__':
    # Set debug=False for deployment
    app.run(debug=False, host='0.0.0.0', 
    port=int(os.environ.get('PORT', 5000)))