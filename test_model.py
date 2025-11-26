import tensorflow as tf

# Load your model
model = tf.keras.models.load_model('face_emotionModel.h5')  # Make sure the file is in the same folder

# Check model structure
model.summary()