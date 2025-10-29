import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

# === CONFIG ===
DATA_DIR = "./preprocessed_data"
MODEL_PATH = "./brain_tumor_cnn_model.h5"
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "pituitary_tumor", "no_tumor"]

# === STEP 1: Load data & model ===
print(" Loading model and data...")
model = tf.keras.models.load_model(MODEL_PATH)

X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

# === STEP 2: Predict ===
print(" Evaluating on test data...")
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# === STEP 3: Metrics ===
print(" Generating classification report...")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

cm = confusion_matrix(y_test, y_pred)
acc = np.mean(y_pred == y_test)
print(f" Overall Test Accuracy: {acc*100:.2f}%")

# === STEP 4: Plot Confusion Matrix ===
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - MRI Tumor Classification")
plt.tight_layout()
plt.show()

# === STEP 5: Show Sample Predictions ===
plt.figure(figsize=(10, 10))
for i in range(9):
    idx = np.random.randint(0, len(X_test))
    plt.subplot(3, 3, i + 1)
    plt.imshow(X_test[idx])
    true_label = CLASS_NAMES[y_test[idx]]
    pred_label = CLASS_NAMES[y_pred[idx]]
    color = "green" if true_label == pred_label else "red"
    plt.title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=9)
    plt.axis("off")

plt.suptitle(" Sample Predictions on MRI Images", fontsize=14)
plt.tight_layout()
plt.show()
