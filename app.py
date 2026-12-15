# app.py
"""PneumoDetect web app: a FastAPI server that serves the upload page and
returns pneumonia predictions for uploaded chest X-ray images.

Run with:  uvicorn app:app --reload
"""
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import gdown
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

# --- Configuration ---
# Must match model_path in cleaned_script.py, so a retrained model is what the app serves
MODEL_PATH = 'model_new.keras'
# Extract the ID from your Google Drive share link
DRIVE_FILE_ID = '1gXYyVyZyRraq_jYY8omDw3dHBjP9NNQX'
IMAGE_SIZE = (64, 64)  # must match the input size the model was trained on
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
STATIC_DIR = Path(__file__).parent / 'static'

# VGG16's last convolutional layer, used for the Grad-CAM heatmap. At the model's
# 64x64 input it is a 4x4 grid, so the heatmap is coarse but class-specific.
GRADCAM_LAYER = 'block5_conv3'

model = None
layer_chain = None  # every layer of the model in order, with VGG16 unpacked (see build_layer_chain)


def ensure_model_file():
    """Download the model from Google Drive if it isn't present locally."""
    if os.path.exists(MODEL_PATH):
        return
    print(f"Model not found at '{MODEL_PATH}'. Downloading from Google Drive...")
    # Download to a temp name so a failed download never leaves a partial model file
    tmp_path = MODEL_PATH + '.part'
    try:
        result = gdown.download(id=DRIVE_FILE_ID, output=tmp_path, quiet=False)
        if result is None or not os.path.exists(tmp_path):
            raise RuntimeError("gdown returned no file")
        os.replace(tmp_path, MODEL_PATH)
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError(
            "Could not download the model from Google Drive. Check DRIVE_FILE_ID "
            f"and that the file is shared as 'Anyone with the link'. Details: {e}"
        ) from e


def load_pneumonia_model():
    ensure_model_file()
    # Imported here so the server module stays importable without loading TensorFlow
    from tensorflow.keras.models import load_model
    try:
        return load_model(MODEL_PATH)
    except Exception as e:
        raise RuntimeError(
            f"Could not load the model from '{MODEL_PATH}'. If the file is corrupt, "
            f"delete it and restart the app to download it again. Details: {e}"
        ) from e


def build_layer_chain(model):
    """List the model's layers in order, with the nested VGG16 unpacked.

    The model is VGG16 -> pooling -> dense layers, all strictly sequential.
    Running an image through this list one layer at a time gives the same
    output as model.predict, but lets us capture the convolution output and
    its gradient for Grad-CAM in the same pass that produces the prediction.
    """
    from tensorflow.keras.layers import InputLayer
    chain = []
    for layer in model.layers:
        if isinstance(layer, InputLayer):
            continue
        if layer.name == 'vgg16':
            chain.extend(l for l in layer.layers if not isinstance(l, InputLayer))
        else:
            chain.append(layer)
    if GRADCAM_LAYER not in [l.name for l in chain]:
        raise RuntimeError(f"Model has no layer named '{GRADCAM_LAYER}'; cannot compute heatmaps.")
    return chain


def predict_with_heatmap(processed: np.ndarray):
    """Return (pneumonia probability, Grad-CAM heatmap as a 2D list scaled 0-1).

    The heatmap shows which regions pushed the model towards the class it
    predicted (pneumonia or normal)."""
    import tensorflow as tf
    x = tf.convert_to_tensor(processed)
    with tf.GradientTape() as tape:
        conv = None
        for layer in layer_chain:
            x = layer(x, training=False)
            if layer.name == GRADCAM_LAYER:
                conv = x
                tape.watch(conv)
        prob = x[0, 0]
        # Score of the predicted class
        score = prob if prob > 0.5 else 1 - prob
    grads = tape.gradient(score, conv)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1)).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return float(prob), np.round(cam.astype(float), 3).tolist()


def check_looks_like_xray(img: Image.Image):
    """Reject images that are clearly not chest X-rays. Returns an error message, or None.

    This is a simple sanity check, not a classifier: X-rays are grayscale,
    roughly square-ish and have real contrast. A grayscale photo of something
    else will still get through."""
    w, h = img.size
    if not 0.5 <= w / h <= 2.0:
        return "This image is too wide or too tall to be a chest X-ray."
    small = img.convert("RGB")
    small.thumbnail((128, 128))
    arr = np.asarray(small, dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Colourfulness (Hasler & Suesstrunk, 2003): 0 for grayscale, roughly 30+ for ordinary photos
    rg, yb = r - g, 0.5 * (r + g) - b
    colourfulness = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    if colourfulness > 15:
        return "This image is in colour, so it doesn't look like an X-ray. Please upload a chest X-ray."
    if arr.mean(axis=-1).std() < 12:
        return "This image is almost blank. Please upload a chest X-ray."
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, layer_chain
    model = load_pneumonia_model()
    layer_chain = build_layer_chain(model)
    yield


app = FastAPI(title="PneumoDetect", lifespan=lifespan)
# Sample X-rays from the test set, shown on the page for people without an X-ray to hand
app.mount("/samples", StaticFiles(directory=STATIC_DIR / 'samples'), name="samples")


def preprocess_image(img: Image.Image) -> np.ndarray:
    """Match training preprocessing: RGB, 64x64, float32 scaled to 0-1."""
    img = img.convert("RGB").resize(IMAGE_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / 'index.html')


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


# A plain `def` (not async) so FastAPI runs the CPU-heavy prediction in a worker thread
@app.post("/predict")
def predict(file: UploadFile = File(...)):
    image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large (max 10 MB).")
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Could not read the file as an image. Please upload a JPG or PNG.")

    problem = check_looks_like_xray(img)
    if problem:
        raise HTTPException(status_code=422, detail=problem)

    pneumonia_prob, heatmap = predict_with_heatmap(preprocess_image(img))
    is_pneumonia = pneumonia_prob > 0.5
    return {
        "is_pneumonia": is_pneumonia,
        "label": "PNEUMONIA Detected" if is_pneumonia else "NORMAL (No Pneumonia)",
        "pneumonia_probability": pneumonia_prob,
        # Confidence in the predicted label
        "confidence": pneumonia_prob if is_pneumonia else 1 - pneumonia_prob,
        # Grad-CAM grid (rows top to bottom), 0-1: regions that drove the prediction.
        # It covers the whole image, which the model sees stretched to 64x64.
        "heatmap": heatmap,
    }
