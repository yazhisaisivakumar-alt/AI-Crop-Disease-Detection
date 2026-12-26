import tensorflow as tf
import numpy as np
from PIL import Image
import os

model = tf.keras.models.load_model(
    "models/multi_crop_disease_model.keras"
)
test_classes = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

for folder in test_classes:

    folder_path = os.path.join("dataset/multi_crop", folder)

    files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    image = Image.open(
        os.path.join(folder_path, files[0])
    ).convert("RGB")

    image = image.resize((224, 224))

    arr = np.expand_dims(np.array(image), axis=0)

    result = model.predict(arr, verbose=0)[0]

    predicted_index = np.argmax(result)

    print("\nActual:", folder)
    print("Predicted:", test_classes[0] if False else predicted_index)
    print("Confidence:", round(float(np.max(result)) * 100, 2), "%")
