import os
import zipfile

# === CONFIGURATION ===
# This version searches both current folder and ./data/
SEARCH_DIRS = ["./", "./data"]
EXTRACTED_DIR = "./Brain_Tumor_Dataset"

# === STEP 1: Find the zip file ===
zip_files = []

for path in SEARCH_DIRS:
    if os.path.exists(path):
        for f in os.listdir(path):
            if f.lower().endswith(".zip"):
                zip_files.append(os.path.join(path, f))

if not zip_files:
    print("❌ No .zip file found in project folder or ./data/. Please place your dataset zip here.")
    exit()

zip_path = zip_files[0]
print(f"📦 Found dataset: {zip_path}")

# === STEP 2: Create extract folder ===
os.makedirs(EXTRACTED_DIR, exist_ok=True)

# === STEP 3: Extract ===
print("🔄 Extracting files... please wait...")
with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(EXTRACTED_DIR)

print(f"✅ Extraction complete! Files are saved in: {EXTRACTED_DIR}")

# === STEP 4: Count total images ===
image_count = 0
for root, dirs, files in os.walk(EXTRACTED_DIR):
    for file in files:
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_count += 1

print(f"🖼️ Total images extracted: {image_count}")

# === STEP 5: Preview folder names ===
print("\n📂 Subfolders found:")
for folder in os.listdir(EXTRACTED_DIR):
    print("   -", folder)
