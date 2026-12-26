import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("models/tomato_disease_model.keras")

image_path = "test_images/test_leaf.jpg"

image = Image.open(image_path).convert("RGB")
image = image.resize((224, 224))

image_array = np.array(image)
image_array = np.expand_dims(image_array, axis=0)

prediction = model.predict(image_array)

classes = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]

result = classes[np.argmax(prediction)]

confidence = np.max(prediction) * 100

print("Prediction:", result)
print("Confidence:", round(float(confidence), 2), "%")