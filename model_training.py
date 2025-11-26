import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory

# -------------------------
# Step 1: Set parameters
# -------------------------
train_dir = "Train"
test_dir = "Test"

IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 32
EPOCHS = 15

# -------------------------
# Step 2: Load datasets
# -------------------------
train_ds = image_dataset_from_directory(
    train_dir,
    labels='inferred',
    label_mode='int',
    batch_size=BATCH_SIZE,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    color_mode="grayscale",
    shuffle=True
)

# Save class names BEFORE mapping
class_names = train_ds.class_names
print("Classes detected:", class_names)

test_ds = image_dataset_from_directory(
    test_dir,
    labels='inferred',
    label_mode='int',
    batch_size=BATCH_SIZE,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    color_mode="grayscale",
    shuffle=False
)

# -------------------------
# Step 3: Normalize pixel values
# -------------------------
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# -------------------------
# Step 4: Build CNN model
# -------------------------
num_classes = len(class_names)

model = models.Sequential([
    layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
    
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

# -------------------------
# Step 5: Compile model
# -------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# Step 6: Train model
# -------------------------
model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS
)

# -------------------------
# Step 7: Save trained model
# -------------------------
model.save("face_emotionModel.h5")
print("Model saved as face_emotionModel.h5")