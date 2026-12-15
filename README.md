# PneumoDetect

A web app that looks at a chest X-ray and predicts whether it shows signs of pneumonia. You upload an image, and a deep-learning model trained on labeled chest X-rays returns a prediction with a confidence score.

> **Note:** This is a student machine-learning project, not a medical device. Its predictions are not a diagnosis and should not be used for clinical decisions.

## How it works

1. **Upload** a chest X-ray (JPG or PNG) on the web page, or pick one of the sample X-rays from the test set.
2. **Preprocess:** the image is converted to RGB, resized to 64×64 pixels and normalized.
3. **Predict:** a convolutional neural network outputs the probability of pneumonia. Above 0.5 is reported as *Pneumonia detected*; otherwise *Normal*.
4. **Display:** the app shows the result, plus a heatmap of the areas that influenced it most.

## Features

- **Sample X-rays:** six labelled X-rays from the test set (never seen in training), so anyone can try the app and see whether the model gets each one right.
- **Heatmap (Grad-CAM):** highlights the regions that drove the prediction, computed from VGG16's last convolutional layer. At the model's 64×64 input this is a 4×4 grid, so it is coarse; it is most useful for spotting when the model looks outside the lungs.
- **Non-X-ray check:** colour photos, near-blank images and very wide or tall images are rejected before prediction. This is a simple sanity check, not a classifier: a grayscale photo of something else will still get through.
- **Viewer tools:** zoom (buttons or scroll wheel), drag to pan, brightness, contrast, invert and a heatmap toggle.

## The model

The classifier uses **transfer learning** from **VGG16**, a CNN pre-trained on ImageNet. The pre-trained convolutional layers are frozen and used as a feature extractor, with a small classification head trained on top:

```
VGG16 (frozen, ImageNet weights)
  → Global Average Pooling
  → Dense(128, ReLU)
  → Dense(64, ReLU)
  → Dense(1, sigmoid)
```

- **Loss:** binary cross-entropy
- **Optimizer:** SGD (learning rate 1e-4, momentum 0.9)
- **Training:** 15 epochs, batch size 32, with 10% of the training set held out for validation. The checkpoint with the best validation accuracy is saved, and that saved model is what gets scored on the test set.

`cleaned_script.py` also includes the other approaches explored along the way:

- A fully connected (dense) baseline classifier
- A custom CNN with L2 regularization and dropout
- Transfer learning with VGG19, ResNet50 and DenseNet121 as alternatives to VGG16
- Data augmentation (rotation, shear, scaling, flips) using `imgaug`, including a "field data" test set of deliberately messier images to check how the model holds up on less clean inputs

## Project structure

| File | Purpose |
|---|---|
| `app.py` | FastAPI server: loads the trained model, serves the upload page and a `/predict` API |
| `static/index.html` | The upload page |
| `static/samples/` | Sample X-rays from the test set |
| `cleaned_script.py` | Data loading, augmentation, model definitions and the training pipeline |
| `requirements.txt` | Python dependencies |
| `packages.txt` | System packages needed by OpenCV |
| `.devcontainer/` | Config to run the app in GitHub Codespaces |

## Running it

### In GitHub Codespaces (easiest)

Open the repo in a Codespace. The dev container installs everything and starts the app automatically on port 8000.

### Locally

Requires Python 3.11.

```bash
git clone https://github.com/aadhityamenon/PneumoDetect.git
cd PneumoDetect
pip install -r requirements.txt
uvicorn app:app --reload
```

On first launch, the app downloads the trained model (`model_new.keras`) from Google Drive. Then open `http://localhost:8000` in your browser.

### Using the API

The page calls a JSON API that you can also use directly:

```bash
curl -F "file=@xray.jpg" http://localhost:8000/predict
```

```json
{
  "is_pneumonia": true,
  "label": "PNEUMONIA Detected",
  "pneumonia_probability": 0.62,
  "confidence": 0.62,
  "heatmap": [[0.27, 0.26, 0.51, 0.71], [0.40, 0.86, 1.0, 0.69], [0.12, 0.44, 0.77, 0.40], [0.0, 0.0, 0.0, 0.0]]
}
```

`heatmap` is the Grad-CAM grid (rows top to bottom, 0–1) covering the whole image. Images that fail the non-X-ray check get HTTP 422 with an explanation in `detail`.

Interactive API docs are at `http://localhost:8000/docs`.

### Retraining the model

```bash
python cleaned_script.py
```

This downloads the chest X-ray dataset and metadata, trains the VGG16 transfer-learning model, plots training vs. validation accuracy, saves the best model as `model_new.keras` and reports its test accuracy. Restart the app afterwards and it serves the new model. (To deploy it elsewhere, upload it to Google Drive and update `DRIVE_FILE_ID` in `app.py`.)

## Tech stack

Python · TensorFlow / Keras · FastAPI · scikeras · imgaug · NumPy · pandas · Matplotlib / Seaborn · OpenCV

## Built with

Developed in Google Colab and served as a FastAPI web app.
