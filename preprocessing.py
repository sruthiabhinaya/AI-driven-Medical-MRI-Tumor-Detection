import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

# === CONFIGURATION ===
DATA_DIR = "./Brain_Tumor_Dataset"
IMG_SIZE = 128  # resize to 128x128
OUTPUT_DIR = "./preprocessed_data"

# Class mapping
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "pituitary_tumor", "no_tumor"]
CLASS_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}

# === STEP 1: Verify dataset path ===
if not os.path.exists(DATA_DIR):
    raise FileNotFoundError(f"❌ Dataset folder not found at {DATA_DIR}. Please run extraction.py first.")

print("🔍 Scanning dataset folders...")

# === STEP 2: Load all images recursively ===
images, labels = [], []

for root, dirs, files in os.walk(DATA_DIR):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(root, file)
            for class_name, class_idx in CLASS_MAP.items():
                if class_name in root.lower():
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                        img = img / 255.0
                        images.append(img)
                        labels.append(class_idx)
                    break

print(f"✅ Loaded {len(images)} images.")
if len(images) == 0:
    print("⚠️ No images found! Check your dataset folder structure.")
    exit()

# === STEP 3: Convert to NumPy arrays ===
X = np.array(images, dtype=np.float32)
y = np.array(labels, dtype=np.int32)
print(f"🧠 Dataset shape: X={X.shape}, y={y.shape}")

# === STEP 4: Split into Train / Validation / Test ===
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"📊 Split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

# === STEP 5: Save preprocessed arrays ===
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)
np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
np.save(os.path.join(OUTPUT_DIR, "X_val.npy"), X_val)
np.save(os.path.join(OUTPUT_DIR, "y_val.npy"), y_val)
np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)
np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)

print(f"💾 Saved preprocessed data in: {OUTPUT_DIR}")
print(f"🏷️ Class mapping: {CLASS_MAP}")
