import os
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# ==========================
# Parameters
# ==========================
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 10
MODEL_NAME = "gesture_model.h5"

# ==========================
# Dataset
# ==========================
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    "dataset",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

test_data = datagen.flow_from_directory(
    "dataset",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

num_classes = train_data.num_classes

# ==========================
# Load or Train Model
# ==========================
if os.path.exists(MODEL_NAME):
    print("Loading saved model...")
    model = load_model(MODEL_NAME)

else:
    print("Training new model...")

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu',
               input_shape=(64, 64, 3)),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),

        Flatten(),

        Dense(128, activation='relu'),
        Dropout(0.5),

        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        train_data,
        epochs=EPOCHS,
        validation_data=test_data
    )

    model.save(MODEL_NAME)
    print("\nModel saved as gesture_model.h5")

# ==========================
# Evaluation
# ==========================
loss, accuracy = model.evaluate(test_data)

print(f"\nTest Accuracy: {accuracy*100:.2f}%")

# ==========================
# Predictions
# ==========================
predictions = model.predict(test_data)

y_pred = np.argmax(predictions, axis=1)
y_true = test_data.classes

print("\nClassification Report:\n")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=list(test_data.class_indices.keys())
    )
)

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_true, y_pred))