# AI Crop Disease Detection System

## Project Overview
An AI-based web application that predicts possible leaf diseases from uploaded crop images.

## Supported Crops
- Tomato
- Potato
- Pepper

## Features
- Upload crop leaf images.
- Predict crop and possible disease.
- Display model confidence.
- Show basic disease information.
- User-friendly web interface.

## Technologies Used
- Python
- TensorFlow and Keras
- MobileNetV2
- Flask
- NumPy
- Pillow
- HTML, CSS, JavaScript

## Model Information
- Architecture: MobileNetV2 Transfer Learning
- Image Size: 224 x 224
- Number of Classes: 15
- Validation Accuracy: 88.54%

## How to Run
1. Install dependencies: pip install -r requirements.txt
2. Place the trained model at models/multi_crop_disease_model.keras
3. Run: python app.py
4. Open http://127.0.0.1:5000

## Limitations
Predictions are estimates and may not always be correct for real-world leaf images. This is an educational project.
