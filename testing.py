import gradio as gr
import numpy as np
import tensorflow as tf
import cv2

# === CONFIG ===
MODEL_PATH = "./brain_tumor_cnn_model.h5"
CLASS_NAMES = ["Glioma Tumor", "Meningioma Tumor", "Pituitary Tumor", "No Tumor"]

# === STEP 1: Load trained model ===
print(" Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# === STEP 2: Define prediction function ===
def predict_tumor(img):
    # Convert to array
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)  # shape (1,128,128,3)

    # Predict
    preds = model.predict(img)[0]
    class_idx = np.argmax(preds)
    confidence = float(preds[class_idx])

    result = f" Predicted: {CLASS_NAMES[class_idx]} (Confidence: {confidence*100:.2f}%)"
    return result

# === STEP 3: Create Gradio Interface ===
interface = gr.Interface(
    fn=predict_tumor,
    inputs=gr.Image(type="numpy", label="Upload MRI Image"),
    outputs=gr.Textbox(label="Prediction Result"),
    title=" AI-Driven MRI Tumor Detection",
    description="Upload an MRI scan to detect the type of brain tumor using a trained AI model.",
    examples=[],
)

# === STEP 4: Launch the app ===
if __name__ == "__main__":
    interface.launch(debug=True)
