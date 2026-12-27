
from flask import Flask, render_template, request
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from huggingface_hub import hf_hub_download
from PIL import Image

app = Flask(__name__)

model_path = hf_hub_download(
    repo_id="yazhisai/ai-crop-disease-model",
    filename="multi_crop_disease_model.tflite",
    repo_type="model"
)

interpreter = Interpreter(model_path=model_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

classes = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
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


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    crop = None
    disease = None
    status = None
    description = None

    if request.method == "POST":

        file = request.files.get("image")

        if file and file.filename:

            try:
                image = Image.open(file).convert("RGB")
                image = image.resize((224, 224))

                image_array = np.array(
                    image, dtype=np.float32
                )
                image_array = np.expand_dims(
                    image_array, axis=0
                )

                interpreter.set_tensor(
                    input_details[0]["index"],
                    image_array
                )

                interpreter.invoke()

                result = interpreter.get_tensor(
                    output_details[0]["index"]
                )[0]

                predicted_index = int(np.argmax(result))
                prediction = classes[predicted_index]

                confidence = round(
                    float(result[predicted_index]) * 100, 2
                )

                print("\nUploaded:", file.filename)
                print("TOP 5 PREDICTIONS:")

                for i in np.argsort(result)[::-1][:5]:
                    print(
                        classes[i],
                        round(float(result[i]) * 100, 2),
                        "%"
                    )

                if prediction.startswith("Tomato"):
                    crop = "Tomato"
                    disease_name = prediction[len("Tomato_"):]

                elif prediction.startswith("Potato"):
                    crop = "Potato"
                    disease_name = prediction[len("Potato___"):]

                else:
                    crop = "Pepper"
                    disease_name = prediction[len("Pepper__bell___"):]

                disease = disease_name.replace("__", " ")
                disease = disease.replace("_", " ").strip()

                status = (
                    "Healthy Leaf"
                    if "healthy" in prediction.lower()
                    else "Disease Detected"
                )

                descriptions = {
                    "healthy": "The model classified this leaf as healthy.",
                    "Early_blight": "Early blight may cause brown spots on leaves.",
                    "Late_blight": "Late blight may cause dark patches on leaves.",
                    "Bacterial_spot": "Bacterial spot may cause small dark spots on leaves.",
                    "Leaf_Mold": "Leaf mold may cause yellow areas and mold-like growth on leaves.",
                    "Septoria_leaf_spot": "Septoria leaf spot may cause small circular spots on leaves.",
                    "Spider_mites_Two_spotted_spider_mite": "Spider mites may cause tiny speckles and leaf damage.",
                    "Target_Spot": "Target spot may cause circular spots with ring-like patterns.",
                    "Tomato_YellowLeaf__Curl_Virus": "This virus may cause yellowing and curling of leaves.",
                    "Tomato_mosaic_virus": "Mosaic virus may cause uneven light and dark patterns on leaves."
                }

                description = descriptions.get(
                    disease_name,
                    "Please verify this prediction with an agriculture expert."
                )

            except Exception as e:
                print("Image processing error:", e)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        crop=crop,
        disease=disease,
        status=status,
        description=description
    )


if __name__ == "__main__":
    app.run(debug=True)

