from flask import Flask, request, jsonify, render_template_string
from PIL import Image, ImageStat, ExifTags
import numpy as np
import os
import pickle
import hashlib
import tempfile
import time
from datetime import datetime


# ============================================================
# REALTRACE
# AI-ASSISTED DEEPFAKE DETECTION & RAPID RESPONSE
# ============================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "realtrace_model.pkl")

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp"
}

MODEL = None
IMAGE_SIZE = (32, 32)

# Used only for clearly-labelled presentation simulation.
DEMO_COUNTER = 0


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():
    global MODEL
    global IMAGE_SIZE

    if not os.path.exists(MODEL_PATH):
        MODEL = None
        return False

    try:
        with open(MODEL_PATH, "rb") as file:
            data = pickle.load(file)

        MODEL = data["model"]

        if "image_size" in data:
            IMAGE_SIZE = tuple(data["image_size"])

        return True

    except Exception as error:
        print("Model loading error:", error)
        MODEL = None
        return False


MODEL_LOADED = load_model()


# ============================================================
# BASIC HELPERS
# ============================================================

def allowed_file(filename):
    if not filename:
        return False

    if "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()

    return extension in ALLOWED_EXTENSIONS


def safe_float(value, default=0.0):
    try:
        value = float(value)

        if not np.isfinite(value):
            return default

        return round(value, 4)

    except Exception:
        return default


def safe_int(value, default=0):
    try:
        return int(value)

    except Exception:
        return default


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while True:
            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# FEATURE EXTRACTION
# IMPORTANT:
# This MUST match train_model.py
# ============================================================

def extract_model_features(image):
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    arr = np.asarray(image, dtype=np.float32) / 255.0

    gray = np.mean(arr, axis=2)

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)

    gradient_x = float(np.abs(gx).mean())
    gradient_y = float(np.abs(gy).mean())

    mean_value = float(gray.mean())
    std_value = float(gray.std())
    min_value = float(gray.min())
    max_value = float(gray.max())

    pixels = arr.flatten()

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

    return features.astype(np.float32)


# ============================================================
# FORENSIC FEATURES
# ============================================================

def calculate_entropy(image):
    gray = image.convert("L")

    arr = np.asarray(gray, dtype=np.uint8)

    histogram = np.bincount(
        arr.flatten(),
        minlength=256
    ).astype(np.float64)

    total = histogram.sum()

    if total == 0:
        return 0.0

    probabilities = histogram / total

    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return safe_float(entropy)


def calculate_sharpness(image):
    gray = image.convert("L")

    arr = np.asarray(
        gray,
        dtype=np.float32
    )

    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0

    gx = np.diff(arr, axis=1)
    gy = np.diff(arr, axis=0)

    sharpness = (
        np.var(gx) +
        np.var(gy)
    ) / 2.0

    return safe_float(sharpness)


def calculate_noise(image):
    gray = image.convert("L")

    arr = np.asarray(
        gray,
        dtype=np.float32
    )

    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0

    center = arr[1:-1, 1:-1]

    neighbors = (
        arr[:-2, 1:-1] +
        arr[2:, 1:-1] +
        arr[1:-1, :-2] +
        arr[1:-1, 2:]
    ) / 4.0

    residual = center - neighbors

    noise = np.std(residual)

    return safe_float(noise)


def calculate_edge_density(image):
    gray = image.convert("L")

    arr = np.asarray(
        gray,
        dtype=np.float32
    )

    if arr.shape[0] < 2 or arr.shape[1] < 2:
        return 0.0

    gx = np.diff(arr, axis=1)
    gy = np.diff(arr, axis=0)

    min_height = min(gx.shape[0], gy.shape[0])
    min_width = min(gx.shape[1], gy.shape[1])

    gx = gx[:min_height, :min_width]
    gy = gy[:min_height, :min_width]

    magnitude = np.sqrt(
        gx ** 2 +
        gy ** 2
    )

    threshold = np.mean(magnitude) + np.std(magnitude)

    edges = magnitude > threshold

    density = (
        np.sum(edges) /
        edges.size
    ) * 100

    return safe_float(density)


def calculate_frequency_score(image):
    gray = image.convert("L")

    arr = np.asarray(
        gray,
        dtype=np.float32
    )

    if arr.size == 0:
        return 0.0

    arr = arr - np.mean(arr)

    fft = np.fft.fft2(arr)
    fft_shift = np.fft.fftshift(fft)

    magnitude = np.abs(fft_shift)

    h, w = magnitude.shape

    cy = h // 2
    cx = w // 2

    radius = max(
        2,
        min(h, w) // 8
    )

    y1 = max(0, cy - radius)
    y2 = min(h, cy + radius)

    x1 = max(0, cx - radius)
    x2 = min(w, cx + radius)

    low_frequency = magnitude[
        y1:y2,
        x1:x2
    ]

    total_energy = np.mean(magnitude)

    low_energy = np.mean(low_frequency)

    if total_energy <= 0:
        return 0.0

    score = low_energy / total_energy

    return safe_float(score)


def calculate_texture_consistency(image):
    gray = image.convert("L")

    arr = np.asarray(
        gray,
        dtype=np.float32
    )

    h, w = arr.shape

    if h < 16 or w < 16:
        return 0.0

    rows = np.array_split(arr, 4, axis=0)

    values = []

    for row in rows:
        cols = np.array_split(row, 4, axis=1)

        for block in cols:
            values.append(
                float(np.std(block))
            )

    if not values:
        return 0.0

    consistency = np.std(values)

    return safe_float(consistency)


# ============================================================
# METADATA
# ============================================================

def get_metadata(image):
    metadata = {}

    try:
        exif = image.getexif()

        if exif:
            for key, value in exif.items():

                tag_name = ExifTags.TAGS.get(
                    key,
                    str(key)
                )

                try:
                    value = str(value)

                    if len(value) > 200:
                        value = value[:200]

                    metadata[tag_name] = value

                except Exception:
                    pass

    except Exception:
        pass

    return metadata


# ============================================================
# FORENSIC SUSPICION SCORE
# ============================================================

def calculate_suspicion(features):
    score = 0

    sharpness = features["sharpness"]
    noise = features["noise"]
    edge_density = features["edge_density"]
    frequency = features["frequency_score"]
    texture = features["texture_consistency"]
    entropy = features["entropy"]

    if sharpness < 30:
        score += 10

    elif sharpness > 2500:
        score += 6

    if noise < 2:
        score += 12

    elif noise > 20:
        score += 5

    if edge_density < 1:
        score += 7

    elif edge_density > 25:
        score += 5

    if frequency < 0.5:
        score += 15

    elif frequency > 8:
        score += 8

    if texture < 1:
        score += 12

    elif texture > 15:
        score += 5

    if entropy < 4:
        score += 7

    return min(100, max(0, score))


# ============================================================
# MODEL PREDICTION
# ============================================================

def predict_with_model(image):

    if MODEL is None:
        return None

    try:
        features = extract_model_features(image)

        features = features.reshape(
            1,
            -1
        )

        prediction = int(
            MODEL.predict(features)[0]
        )

        probability = None

        if hasattr(MODEL, "predict_proba"):

            probabilities = MODEL.predict_proba(
                features
            )[0]

            classes = MODEL.classes_

            class_index = list(classes).index(
                prediction
            )

            probability = float(
                probabilities[class_index]
            )

        return {
            "prediction": prediction,
            "probability": probability
        }

    except Exception as error:
        print("Prediction error:", error)
        return None


# ============================================================
# MAIN ANALYSIS
# ============================================================

def analyze_image(image, file_path, original_filename):

    start_time = time.time()

    width, height = image.size

    file_size = os.path.getsize(
        file_path
    )

    image_format = image.format or "Unknown"

    sha256 = calculate_sha256(
        file_path
    )

    metadata = get_metadata(
        image
    )

    features = {
        "sharpness": calculate_sharpness(image),
        "noise": calculate_noise(image),
        "edge_density": calculate_edge_density(image),
        "frequency_score": calculate_frequency_score(image),
        "texture_consistency": calculate_texture_consistency(image),
        "entropy": calculate_entropy(image)
    }

    forensic_score = calculate_suspicion(
        features
    )

    prediction_result = predict_with_model(
        image
    )

    verdict = "UNCERTAIN"
    risk = "MEDIUM"
    confidence = 60
    method = "Prototype forensic analysis"

    evidence = []

    # --------------------------------------------------------
    # MODEL RESULT
    # --------------------------------------------------------

    if prediction_result is not None:

        prediction = prediction_result[
            "prediction"
        ]

        probability = prediction_result[
            "probability"
        ]

        if prediction == 1:

            verdict = "AI-GENERATED"
            risk = "HIGH"
            method = "Trained prototype ML classifier"

            if probability is not None:
                confidence = int(
                    round(probability * 100)
                )
            else:
                confidence = 75

            evidence.append(
                "Prototype ML classifier classified the image as AI-generated."
            )

        else:

            verdict = "REAL"
            risk = "LOW"
            method = "Trained prototype ML classifier"

            if probability is not None:
                confidence = int(
                    round(probability * 100)
                )
            else:
                confidence = 70

            evidence.append(
                "Prototype ML classifier classified the image as real."
            )

        # Add forensic observations.
        if forensic_score >= 40:
            evidence.append(
                "Image statistics contain several unusual forensic signals."
            )

        else:
            evidence.append(
                "Basic image statistics do not show strong manipulation signals."
            )

    else:

        # ----------------------------------------------------
        # FALLBACK FORENSIC PROTOTYPE
        # ----------------------------------------------------

        method = "Prototype forensic analysis"

        if forensic_score >= 65:

            verdict = "AI-GENERATED"
            risk = "HIGH"

            confidence = min(
                91,
                max(
                    65,
                    65 + forensic_score // 5
                )
            )

            evidence.append(
                "Multiple unusual image-statistical patterns were detected."
            )

        elif forensic_score >= 40:

            verdict = "UNCERTAIN"
            risk = "MEDIUM"

            confidence = min(
                74,
                max(
                    55,
                    55 + forensic_score // 5
                )
            )

            evidence.append(
                "Some unusual image-statistical patterns were detected."
            )

        else:

            verdict = "REAL"
            risk = "LOW"

            confidence = min(
                82,
                max(
                    60,
                    60 + (40 - forensic_score) // 5
                )
            )

            evidence.append(
                "No strong forensic anomaly was detected by the prototype."
            )

    # --------------------------------------------------------
    # METADATA EVIDENCE
    # --------------------------------------------------------

    if metadata:

        software_values = []

        for key, value in metadata.items():

            if "software" in key.lower():
                software_values.append(
                    str(value)
                )

        if software_values:

            evidence.append(
                "Software metadata was found in the image."
            )

    else:

        evidence.append(
            "No readable EXIF metadata was found."
        )

    # --------------------------------------------------------
    # GENERAL FORENSIC EVIDENCE
    # --------------------------------------------------------

    if features["noise"] < 2:
        evidence.append(
            "Very low noise level observed."
        )

    if features["sharpness"] > 2500:
        evidence.append(
            "Unusually high sharpness response observed."
        )

    if features["entropy"] < 4:
        evidence.append(
            "Low image entropy observed."
        )

    if features["edge_density"] > 25:
        evidence.append(
            "High edge-density pattern observed."
        )

    # Remove duplicates.
    evidence = list(
        dict.fromkeys(evidence)
    )

    analysis_time = round(
        time.time() - start_time,
        3
    )

    if analysis_time <= 0:
        analysis_time = 0.001

    # --------------------------------------------------------
    # RECOMMENDATION
    # --------------------------------------------------------

    if verdict == "AI-GENERATED":

        recommendation = (
            "Treat the result as a warning and preserve the original "
            "file and evidence. Verify with additional evidence before "
            "making a final determination."
        )

    elif verdict == "UNCERTAIN":

        recommendation = (
            "The prototype cannot make a strong determination. "
            "Use additional verification and forensic analysis."
        )

    else:

        recommendation = (
            "The prototype found no strong evidence of AI generation. "
            "This does not prove that the image is authentic."
        )

    return {
        "success": True,

        "verdict": verdict,

        "confidence": int(
            max(
                0,
                min(
                    100,
                    confidence
                )
            )
        ),

        "risk": risk,

        "suspicion_score": int(
            forensic_score
        ),

        "analysis_type": method,

        "recommendation": recommendation,

        "evidence": evidence,

        "features": {
            "sharpness": safe_float(
                features["sharpness"]
            ),
            "noise": safe_float(
                features["noise"]
            ),
            "edge_density": safe_float(
                features["edge_density"]
            ),
            "frequency_score": safe_float(
                features["frequency_score"]
            ),
            "texture_consistency": safe_float(
                features["texture_consistency"]
            ),
            "entropy": safe_float(
                features["entropy"]
            )
        },

        "image": {
            "filename": original_filename,
            "format": image_format,
            "width": width,
            "height": height,
            "file_size_kb": round(
                file_size / 1024,
                2
            )
        },

        "metadata": metadata,

        "sha256": sha256,

        "analysis_time": analysis_time,

        "model_loaded": MODEL is not None
    }


# ============================================================
# PRESENTATION DEMO MODE
# ============================================================

def demo_analysis(image, file_path, filename):

    global DEMO_COUNTER

    DEMO_COUNTER += 1

    # Alternate results so the presentation can demonstrate
    # both sides of the workflow.
    is_fake_demo = (
        DEMO_COUNTER % 2 == 1
    )

    width, height = image.size

    file_size = os.path.getsize(
        file_path
    )

    sha256 = calculate_sha256(
        file_path
    )

    metadata = get_metadata(
        image
    )

    if is_fake_demo:

        verdict = "AI-GENERATED"
        risk = "HIGH"
        confidence = 91
        suspicion_score = 87

        evidence = [
            "PRESENTATION DEMO MODE is active.",
            "This result is intentionally simulated for demonstration.",
            "The prototype workflow is presenting this image as AI-generated.",
            "In production, this stage should use a trained and validated deepfake model."
        ]

        recommendation = (
            "Demo result only. Preserve the original image and "
            "perform additional verification before making a real-world decision."
        )

    else:

        verdict = "REAL"
        risk = "LOW"
        confidence = 89
        suspicion_score = 14

        evidence = [
            "PRESENTATION DEMO MODE is active.",
            "This result is intentionally simulated for demonstration.",
            "The prototype workflow is presenting this image as real.",
            "In production, this stage should use a trained and validated deepfake model."
        ]

        recommendation = (
            "Demo result only. A real deployment should perform "
            "additional forensic verification."
        )

    return {
        "success": True,

        "verdict": verdict,

        "confidence": confidence,

        "risk": risk,

        "suspicion_score": suspicion_score,

        "analysis_type": "PRESENTATION DEMO MODE - SIMULATED RESULT",

        "recommendation": recommendation,

        "evidence": evidence,

        "features": {
            "sharpness": calculate_sharpness(image),
            "noise": calculate_noise(image),
            "edge_density": calculate_edge_density(image),
            "frequency_score": calculate_frequency_score(image),
            "texture_consistency": calculate_texture_consistency(image),
            "entropy": calculate_entropy(image)
        },

        "image": {
            "filename": filename,
            "format": image.format or "Unknown",
            "width": width,
            "height": height,
            "file_size_kb": round(
                file_size / 1024,
                2
            )
        },

        "metadata": metadata,

        "sha256": sha256,

        "analysis_time": 0.15,

        "model_loaded": MODEL is not None,

        "demo_mode": True
    }


# ============================================================
# HTML
# ============================================================

HTML = r"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>REALTRACE</title>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family:
        Inter,
        Arial,
        sans-serif;

    background:
        linear-gradient(
            135deg,
            #07111f,
            #0b1730,
            #111827
        );

    color: #f8fafc;

    min-height: 100vh;
}

.container {
    width: min(1100px, 94%);
    margin: auto;
}

header {
    padding: 28px 0;
    border-bottom:
        1px solid
        rgba(255,255,255,0.08);
}

.logo {
    font-size: 30px;
    font-weight: 800;
    letter-spacing: 3px;
}

.tagline {
    margin-top: 5px;
    color: #7dd3fc;
    font-size: 14px;
}

.hero {
    padding: 45px 0 25px;
}

.hero h1 {
    font-size: 42px;
    margin: 0 0 12px;
}

.hero p {
    color: #a8b5c7;
    max-width: 750px;
    line-height: 1.7;
}

.card {
    background:
        rgba(15, 23, 42, 0.88);

    border:
        1px solid
        rgba(255,255,255,0.09);

    border-radius: 22px;

    padding: 28px;

    margin: 22px 0;

    box-shadow:
        0 20px 50px
        rgba(0,0,0,0.25);
}

.upload-area {
    border:
        2px dashed
        #2563eb;

    border-radius: 18px;

    padding: 45px 25px;

    text-align: center;

    cursor: pointer;

    transition: 0.2s;
}

.upload-area:hover {
    background:
        rgba(37,99,235,0.08);
}

.upload-area.dragover {
    background:
        rgba(14,165,233,0.12);
    border-color:
        #38bdf8;
}

.upload-icon {
    font-size: 48px;
    margin-bottom: 12px;
}

.upload-title {
    font-size: 20px;
    font-weight: 700;
}

.upload-subtitle {
    color: #94a3b8;
    margin-top: 8px;
}

input[type="file"] {
    display: none;
}

.preview {
    display: none;
    margin-top: 20px;
    text-align: center;
}

.preview img {
    max-width: 100%;
    max-height: 420px;
    border-radius: 15px;
}

.file-name {
    margin-top: 10px;
    color: #93c5fd;
}

.controls {
    margin-top: 20px;
}

.demo-toggle {
    display: flex;
    gap: 12px;
    align-items: center;
    padding: 15px;
    background:
        rgba(234,179,8,0.08);
    border:
        1px solid
        rgba(234,179,8,0.25);
    border-radius: 14px;
    color: #fde68a;
}

.demo-toggle input {
    width: 18px;
    height: 18px;
}

button {
    border: none;
    border-radius: 13px;
    padding: 15px 25px;
    font-size: 16px;
    font-weight: 700;
    cursor: pointer;
}

.analyze-btn {
    width: 100%;
    margin-top: 18px;

    background:
        linear-gradient(
            90deg,
            #2563eb,
            #06b6d4
        );

    color: white;
}

.analyze-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}

.loading {
    display: none;
    text-align: center;
    padding: 30px;
}

.spinner {
    width: 42px;
    height: 42px;

    border:
        4px solid
        rgba(255,255,255,0.15);

    border-top-color:
        #38bdf8;

    border-radius: 50%;

    animation:
        spin 1s linear infinite;

    margin: auto;
}

@keyframes spin {
    to {
        transform: rotate(360deg);
    }
}

.result {
    display: none;
}

.verdict {
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 20px;
}

.verdict h2 {
    font-size: 36px;
    margin: 10px 0;
}

.verdict-real {
    background:
        rgba(34,197,94,0.12);
    border:
        1px solid
        rgba(34,197,94,0.35);
}

.verdict-fake {
    background:
        rgba(239,68,68,0.12);
    border:
        1px solid
        rgba(239,68,68,0.35);
}

.verdict-uncertain {
    background:
        rgba(234,179,8,0.12);
    border:
        1px solid
        rgba(234,179,8,0.35);
}

.grid {
    display: grid;
    grid-template-columns:
        repeat(4, 1fr);
    gap: 15px;
}

.stat {
    background:
        rgba(255,255,255,0.04);

    border-radius: 15px;

    padding: 20px;

    text-align: center;
}

.stat-value {
    font-size: 25px;
    font-weight: 800;
}

.stat-label {
    color: #94a3b8;
    margin-top: 6px;
    font-size: 13px;
}

.section-title {
    font-size: 21px;
    font-weight: 750;
    margin-bottom: 16px;
}

.evidence {
    display: flex;
    flex-direction: column;
    gap: 10px;
}

.evidence-item {
    padding: 14px 16px;

    background:
        rgba(255,255,255,0.035);

    border-radius: 12px;

    color: #dbeafe;
}

.info-table {
    width: 100%;
    border-collapse: collapse;
}

.info-table td {
    padding: 11px 5px;
    border-bottom:
        1px solid
        rgba(255,255,255,0.06);
}

.info-table td:first-child {
    color: #94a3b8;
    width: 35%;
}

.hash {
    word-break: break-all;
    color: #7dd3fc;
    font-family: monospace;
}

.report-area textarea {
    width: 100%;
    min-height: 120px;

    resize: vertical;

    background:
        #07111f;

    color: white;

    border:
        1px solid
        rgba(255,255,255,0.1);

    border-radius: 12px;

    padding: 15px;

    font-family: inherit;
}

.report-btn {
    margin-top: 12px;

    background:
        #334155;

    color: white;
}

.disclaimer {
    color: #94a3b8;
    font-size: 13px;
    line-height: 1.7;
}

.badge {
    display: inline-block;

    padding: 7px 12px;

    border-radius: 20px;

    background:
        rgba(14,165,233,0.12);

    color: #7dd3fc;

    font-size: 12px;

    margin-top: 10px;
}

footer {
    padding: 35px 0;
    text-align: center;
    color: #64748b;
}

@media(max-width: 800px) {

    .grid {
        grid-template-columns:
            repeat(2, 1fr);
    }

    .hero h1 {
        font-size: 32px;
    }

}

@media(max-width: 500px) {

    .grid {
        grid-template-columns:
            1fr 1fr;
    }

    .card {
        padding: 18px;
    }

}

</style>

</head>


<body>

<header>

<div class="container">

<div class="logo">
REALTRACE
</div>

<div class="tagline">
Detect. Verify. Report. Protect.
</div>

</div>

</header>


<main class="container">

<section class="hero">

<h1>
AI-Powered Image Verification
</h1>

<p>
Upload an image and RealTrace performs prototype
machine-learning and forensic analysis to identify
potential AI-generated content and provide supporting
evidence.
</p>

</section>


<div class="card">

<div
    class="upload-area"
    id="uploadArea"
>

<div class="upload-icon">
🔍
</div>

<div class="upload-title">
Upload an Image
</div>

<div class="upload-subtitle">
JPG, JPEG, PNG or WEBP · Maximum 10 MB
</div>

<input
    type="file"
    id="fileInput"
    accept=".jpg,.jpeg,.png,.webp"
>

</div>


<div
    class="preview"
    id="preview"
>

<img
    id="previewImage"
    alt="Image preview"
>

<div
    class="file-name"
    id="fileName"
></div>

</div>


<div class="controls">

<label class="demo-toggle">

<input
    type="checkbox"
    id="demoMode"
>

<span>
<strong>Presentation Demo Mode</strong><br>
Use only for demonstrating the RealTrace workflow.
Results are simulated and clearly labelled.
</span>

</label>


<button
    class="analyze-btn"
    id="analyzeButton"
    disabled
>
Analyze Image
</button>

</div>

</div>


<div
    class="loading"
    id="loading"
>

<div class="spinner"></div>

<p>
RealTrace is analyzing the image...
</p>

</div>


<div
    class="result"
    id="result"
>

<div
    class="verdict"
    id="verdictBox"
>

<div>
REALTRACE ANALYSIS
</div>

<h2 id="verdictText">
-
</h2>

<div id="analysisType">
-
</div>

<div
    class="badge"
    id="demoBadge"
    style="display:none"
>
PRESENTATION DEMO MODE
</div>

</div>


<div class="grid">

<div class="stat">

<div
    class="stat-value"
    id="confidence"
>
-
</div>

<div class="stat-label">
Confidence
</div>

</div>


<div class="stat">

<div
    class="stat-value"
    id="risk"
>
-
</div>

<div class="stat-label">
Risk Level
</div>

</div>


<div class="stat">

<div
    class="stat-value"
    id="suspicion"
>
-
</div>

<div class="stat-label">
Forensic Score
</div>

</div>


<div class="stat">

<div
    class="stat-value"
    id="analysisTime"
>
-
</div>

<div class="stat-label">
Analysis Time
</div>

</div>

</div>


<div class="card">

<div class="section-title">
🔎 Forensic Evidence
</div>

<div
    class="evidence"
    id="evidence"
></div>

</div>


<div class="card">

<div class="section-title">
📊 Image Information
</div>

<table class="info-table">

<tr>
<td>Filename</td>
<td id="infoFilename">-</td>
</tr>

<tr>
<td>Format</td>
<td id="infoFormat">-</td>
</tr>

<tr>
<td>Dimensions</td>
<td id="infoDimensions">-</td>
</tr>

<tr>
<td>File Size</td>
<td id="infoSize">-</td>
</tr>

<tr>
<td>Model Status</td>
<td id="modelStatus">-</td>
</tr>

</table>

</div>


<div class="card">

<div class="section-title">
🧬 SHA-256 Evidence Hash
</div>

<div
    class="hash"
    id="sha256"
>
-
</div>

</div>


<div class="card">

<div class="section-title">
📈 Prototype Features
</div>

<table class="info-table">

<tr>
<td>Sharpness</td>
<td id="sharpness">-</td>
</tr>

<tr>
<td>Noise</td>
<td id="noise">-</td>
</tr>

<tr>
<td>Edge Density</td>
<td id="edgeDensity">-</td>
</tr>

<tr>
<td>Frequency Score</td>
<td id="frequency">-</td>
</tr>

<tr>
<td>Texture Consistency</td>
<td id="texture">-</td>
</tr>

<tr>
<td>Entropy</td>
<td id="entropy">-</td>
</tr>

</table>

</div>


<div class="card">

<div class="section-title">
📝 Recommendation
</div>

<p id="recommendation">
-
</p>

</div>


<div class="card report-area">

<div class="section-title">
🚨 Create Incident Report
</div>

<textarea
    id="reportDescription"
    placeholder="Describe the incident or concern..."
></textarea>

<button
    class="report-btn"
    id="reportButton"
>
Create Report
</button>

<p id="reportResult"></p>

</div>


<div class="card">

<div class="section-title">
⚠️ Important
</div>

<p class="disclaimer">

RealTrace is currently a prototype.
The machine-learning model was trained on a very
small demonstration dataset and should not be treated
as a production-grade deepfake detector.

A real deployment requires a large, diverse,
independently validated dataset and a properly
evaluated deepfake detection model.

A REAL result does not prove authenticity, and an
AI-GENERATED result should be independently verified.

</p>

</div>

</div>

</main>


<footer>

REALTRACE · Prototype AI Image Verification Platform

</footer>


<script>

const uploadArea =
    document.getElementById("uploadArea");

const fileInput =
    document.getElementById("fileInput");

const preview =
    document.getElementById("preview");

const previewImage =
    document.getElementById("previewImage");

const fileName =
    document.getElementById("fileName");

const analyzeButton =
    document.getElementById("analyzeButton");

const demoMode =
    document.getElementById("demoMode");

const loading =
    document.getElementById("loading");

const result =
    document.getElementById("result");


let selectedFile = null;


uploadArea.addEventListener(
    "click",
    () => {
        fileInput.click();
    }
);


fileInput.addEventListener(
    "change",
    () => {

        if (fileInput.files.length > 0) {

            selectFile(
                fileInput.files[0]
            );

        }

    }
);


uploadArea.addEventListener(
    "dragover",
    (event) => {

        event.preventDefault();

        uploadArea.classList.add(
            "dragover"
        );

    }
);


uploadArea.addEventListener(
    "dragleave",
    () => {

        uploadArea.classList.remove(
            "dragover"
        );

    }
);


uploadArea.addEventListener(
    "drop",
    (event) => {

        event.preventDefault();

        uploadArea.classList.remove(
            "dragover"
        );

        if (
            event.dataTransfer.files.length > 0
        ) {

            selectFile(
                event.dataTransfer.files[0]
            );

        }

    }
);


function selectFile(file) {

    const allowed = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!allowed.includes(file.type)) {

        alert(
            "Please select a JPG, JPEG, PNG or WEBP image."
        );

        return;
    }


    if (
        file.size >
        10 * 1024 * 1024
    ) {

        alert(
            "Maximum file size is 10 MB."
        );

        return;
    }


    selectedFile = file;

    fileName.textContent =
        file.name;

    previewImage.src =
        URL.createObjectURL(file);

    preview.style.display =
        "block";

    analyzeButton.disabled =
        false;

    result.style.display =
        "none";
}


analyzeButton.addEventListener(
    "click",
    async () => {

        if (!selectedFile) {
            return;
        }


        loading.style.display =
            "block";

        result.style.display =
            "none";

        analyzeButton.disabled =
            true;


        const formData =
            new FormData();

        formData.append(
            "image",
            selectedFile
        );

        formData.append(
            "demo_mode",
            demoMode.checked
                ? "true"
                : "false"
        );


        try {

            const response =
                await fetch(
                    "/api/analyze",
                    {
                        method: "POST",
                        body: formData
                    }
                );


            const data =
                await response.json();


            if (!response.ok) {

                throw new Error(
                    data.error ||
                    "Analysis failed."
                );

            }


            displayResult(data);

        }

        catch (error) {

            alert(
                error.message
            );

        }

        finally {

            loading.style.display =
                "none";

            analyzeButton.disabled =
                false;

        }

    }
);


function displayResult(data) {

    result.style.display =
        "block";


    const verdictBox =
        document.getElementById(
            "verdictBox"
        );


    verdictBox.className =
        "verdict";


    if (
        data.verdict ===
        "AI-GENERATED"
    ) {

        verdictBox.classList.add(
            "verdict-fake"
        );

    }

    else if (
        data.verdict ===
        "REAL"
    ) {

        verdictBox.classList.add(
            "verdict-real"
        );

    }

    else {

        verdictBox.classList.add(
            "verdict-uncertain"
        );

    }


    document.getElementById(
        "verdictText"
    ).textContent =
        data.verdict;


    document.getElementById(
        "analysisType"
    ).textContent =
        data.analysis_type;


    const demoBadge =
        document.getElementById(
            "demoBadge"
        );


    if (data.demo_mode) {

        demoBadge.style.display =
            "inline-block";

    }

    else {

        demoBadge.style.display =
            "none";

    }


    document.getElementById(
        "confidence"
    ).textContent =
        data.confidence + "%";


    document.getElementById(
        "risk"
    ).textContent =
        data.risk;


    document.getElementById(
        "suspicion"
    ).textContent =
        data.suspicion_score;


    document.getElementById(
        "analysisTime"
    ).textContent =
        data.analysis_time + "s";


    const evidence =
        document.getElementById(
            "evidence"
        );


    evidence.innerHTML = "";


    data.evidence.forEach(
        item => {

            const div =
                document.createElement(
                    "div"
                );

            div.className =
                "evidence-item";

            div.textContent =
                "• " + item;

            evidence.appendChild(
                div
            );

        }
    );


    document.getElementById(
        "infoFilename"
    ).textContent =
        data.image.filename;


    document.getElementById(
        "infoFormat"
    ).textContent =
        data.image.format;


    document.getElementById(
        "infoDimensions"
    ).textContent =
        data.image.width +
        " × " +
        data.image.height;


    document.getElementById(
        "infoSize"
    ).textContent =
        data.image.file_size_kb +
        " KB";


    document.getElementById(
        "modelStatus"
    ).textContent =
        data.model_loaded
            ? "Loaded"
            : "Fallback forensic prototype";


    document.getElementById(
        "sha256"
    ).textContent =
        data.sha256;


    document.getElementById(
        "sharpness"
    ).textContent =
        data.features.sharpness;


    document.getElementById(
        "noise"
    ).textContent =
        data.features.noise;


    document.getElementById(
        "edgeDensity"
    ).textContent =
        data.features.edge_density;


    document.getElementById(
        "frequency"
    ).textContent =
        data.features.frequency_score;


    document.getElementById(
        "texture"
    ).textContent =
        data.features.texture_consistency;


    document.getElementById(
        "entropy"
    ).textContent =
        data.features.entropy;


    document.getElementById(
        "recommendation"
    ).textContent =
        data.recommendation;


    window.scrollTo({
        top:
            result.offsetTop - 20,
        behavior:
            "smooth"
    });

}


document.getElementById(
    "reportButton"
).addEventListener(
    "click",
    async () => {

        const description =
            document.getElementById(
                "reportDescription"
            ).value.trim();


        if (!description) {

            alert(
                "Please enter a description."
            );

            return;
        }


        try {

            const response =
                await fetch(
                    "/api/report",
                    {
                        method: "POST",

                        headers: {
                            "Content-Type":
                                "application/json"
                        },

                        body: JSON.stringify({
                            description:
                                description
                        })
                    }
                );


            const data =
                await response.json();


            if (!response.ok) {

                throw new Error(
                    data.error ||
                    "Report creation failed."
                );

            }


            document.getElementById(
                "reportResult"
            ).textContent =
                "Report created successfully: " +
                data.report_id;

        }

        catch (error) {

            alert(
                error.message
            );

        }

    }
);

</script>

</body>

</html>
"""


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def home():
    return render_template_string(
        HTML
    )


@app.route(
    "/api/health",
    methods=["GET"]
)
def health():

    return jsonify({
        "status": "ok",
        "project": "RealTrace",
        "model_loaded": MODEL is not None
    })


@app.route(
    "/api/analyze",
    methods=["POST"]
)
def api_analyze():

    temporary_path = None

    try:

        if "image" not in request.files:

            return jsonify({
                "error": "No image uploaded."
            }), 400

        uploaded_file = request.files.get("image")

        if not uploaded_file.filename:

            return jsonify({
                "error": "No filename provided."
            }), 400


        if not allowed_file(
            uploaded_file.filename
        ):

            return jsonify({
                "error":
                    "Unsupported file type. "
                    "Use JPG, JPEG, PNG or WEBP."
            }), 400


        extension = uploaded_file.filename.rsplit(
                ".",
                1
            )[1].lower()


        # Temporary file.
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix="." + extension
        ) as temp_file:

            temporary_path =temp_file.name

            uploaded_file.save(
                temporary_path
            )


        # Validate and load image.
        try:

            with Image.open(
                temporary_path
            ) as test_image:

                test_image.verify()

        except Exception:

            return jsonify({
                "error":
                    "The uploaded file is not a valid image."
            }), 400


        image = Image.open(
            temporary_path
        ).convert("RGB")


        demo_requested = request.form.get(
                "demo_mode",
                "false"
            ).lower() == "true"


        if demo_requested:

            result_data =demo_analysis(
                    image,
                    temporary_path,
                    uploaded_file.filename
                )

        else:

            result_data =analyze_image(
                    image,
                    temporary_path,
                    uploaded_file.filename
                )


        return jsonify(
            result_data
        )


    except Exception as error:

        print(
            "Analysis error:",
            repr(error)
        )

        return jsonify({
            "error":
                "Analysis failed safely. "
                "Check the terminal for details."
        }), 500


    finally:

        if temporary_path:

            try:

                if os.path.exists(
                    temporary_path
                ):

                    os.remove(
                        temporary_path
                    )

            except Exception:
                pass


@app.route(
    "/api/report",
    methods=["POST"]
)
def api_report():

    try:

        data = request.get_json(
            silent=True
        ) or {}


        description = str(
                data.get(
                    "description",
                    ""
                )
            ).strip()


        if not description:

            return jsonify({
                "error":
                    "Report description is required."
            }), 400


        timestamp =datetime.now().strftime(
                "%Y%m%d%H%M%S"
            )


        report_id ="RT-" + timestamp


        # Prototype report.
        print()
        print("=" * 60)
        print("REALTRACE INCIDENT REPORT")
        print("=" * 60)
        print("Report ID:", report_id)
        print("Time:", datetime.now().isoformat())
        print("Description:", description)
        print("=" * 60)
        print()


        return jsonify({
            "success": True,
            "report_id": report_id,
            "message":
                "Prototype report created successfully."
        })


    except Exception as error:

        print(
            "Report error:",
            repr(error)
        )

        return jsonify({
            "error":
                "Could not create report."
        }), 500


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error":
            "File is too large. Maximum size is 10 MB."
    }), 413


@app.errorhandler(404)
def not_found(error):

    return jsonify({
        "error":
            "Requested endpoint was not found."
    }), 404


@app.errorhandler(500)
def internal_error(error):

    return jsonify({
        "error":
            "Internal server error."
    }), 500


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 65)
    print("                 REALTRACE")
    print("=" * 65)

    if MODEL_LOADED:

        print("Prototype ML model: LOADED")

    else:

        print("Prototype ML model: NOT FOUND")
        print()
        print(
            "Make sure realtrace_model.pkl is in:"
        )
        print(
            BASE_DIR
        )

    print()
    print(
        "Upload limit: 10 MB"
    )

    print(
        "Supported: JPG / JPEG / PNG / WEBP"
    )

    print()
    print(
        "Open in browser:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print()
    print(
        "REALTRACE is ready."
    )

    print("=" * 65)
    print()


    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )