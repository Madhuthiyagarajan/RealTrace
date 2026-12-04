import os
import pickle
import numpy as np
from PIL import Image

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# REALTRACE - QUICK PROTOTYPE MODEL TRAINING
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REAL_DIR = os.path.join(BASE_DIR, "dataset", "real")
FAKE_DIR = os.path.join(BASE_DIR, "dataset", "fake")

MODEL_PATH = os.path.join(BASE_DIR, "realtrace_model.pkl")

IMAGE_SIZE = (32, 32)


def load_images(folder, label):
    X = []
    y = []

    if not os.path.exists(folder):
        print(f"Folder not found: {folder}")
        return X, y

    for filename in os.listdir(folder):

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        ):
            continue

        path = os.path.join(folder, filename)

        try:
            image = Image.open(path).convert("RGB")
            image = image.resize(IMAGE_SIZE)

            # Convert image to numpy array
            arr = np.asarray(image, dtype=np.float32) / 255.0

            # Add simple image statistics
            gray = np.mean(arr, axis=2)

            # Gradient features
            gx = np.diff(gray, axis=1)
            gy = np.diff(gray, axis=0)

            gradient_x = np.abs(gx).mean()
            gradient_y = np.abs(gy).mean()

            # Basic statistics
            mean_value = gray.mean()
            std_value = gray.std()
            min_value = gray.min()
            max_value = gray.max()

            # Flatten RGB pixels
            pixels = arr.flatten()

            # Extra statistical features
            features = np.concatenate([
                pixels,
                [
                    mean_value,
                    std_value,
                    min_value,
                    max_value,
                    gradient_x,
                    gradient_y
                ]
            ])

            X.append(features)
            y.append(label)

            print(
                f"Loaded: {filename} -> "
                f"{'FAKE' if label == 1 else 'REAL'}"
            )

        except Exception as e:
            print(f"Could not load {filename}: {e}")

    return X, y


print()
print("=" * 60)
print("REALTRACE MODEL TRAINING")
print("=" * 60)
print()

print("Loading REAL images...")
real_X, real_y = load_images(REAL_DIR, 0)

print()
print("Loading AI-GENERATED images...")
fake_X, fake_y = load_images(FAKE_DIR, 1)

X = real_X + fake_X
y = real_y + fake_y

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.int32)

print()
print("-" * 60)
print(f"Total images: {len(X)}")
print(f"Real images:  {sum(y == 0)}")
print(f"Fake images:  {sum(y == 1)}")
print("-" * 60)

if len(X) < 2:
    print()
    print("ERROR: Not enough images.")
    print("Add more images to dataset/real and dataset/fake.")
    raise SystemExit

if len(set(y)) < 2:
    print()
    print("ERROR: Both REAL and FAKE classes are required.")
    raise SystemExit


# ============================================================
# TRAIN MODEL
# ============================================================

print()
print("Training prototype classifier...")

model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=3000,
            C=1.0
        )
    )
])

model.fit(X, y)

print("Training completed!")


# ============================================================
# TRAINING ACCURACY
# ============================================================

accuracy = model.score(X, y)

print()
print(f"Training accuracy: {accuracy * 100:.2f}%")

print()
print("NOTE:")
print("This is a small demonstration model.")
print("It is NOT a production-grade deepfake detector.")
print("More diverse training data is required for real-world use.")


# ============================================================
# SAVE MODEL
# ============================================================

with open(MODEL_PATH, "wb") as file:
    pickle.dump(
        {
            "model": model,
            "image_size": IMAGE_SIZE
        },
        file
    )

print()
print("=" * 60)
print("MODEL SAVED")
print("=" * 60)
print()
print(f"File: {MODEL_PATH}")
print()
print("RealTrace model is ready.")
print()