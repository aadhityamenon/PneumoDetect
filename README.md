# PneumoDetect

A web app that looks at a chest X-ray and predicts whether it shows signs of pneumonia. Upload an image (or try one of the built-in samples) and a deep-learning model returns a verdict, with a heatmap showing which parts of the X-ray drove its decision.

> **Note:** This is a student machine-learning project, not a medical device. Its predictions are not a diagnosis and should not be used for clinical decisions.

![PneumoDetect showing a sample chest X-ray with the pneumonia verdict and a heatmap over the chest](docs/screenshot.png)

## Features

- **Upload or drop a chest X-ray** (JPG or PNG) and get a verdict: *Pneumonia detected* or *No pneumonia detected*.
- **Sample X-rays:** six labelled X-rays from the test set (never seen in training), so anyone can try the app and see whether the model gets each one right.
- **Heatmap (Grad-CAM):** highlights the regions that drove the prediction. It is most useful for spotting when the model is looking somewhere other than the lungs.
- **Viewer tools:** zoom (buttons or scroll wheel), drag to pan, brightness, contrast, invert and a heatmap toggle.
- **Non-X-ray check:** colour photos, near-blank images and very wide or tall images are rejected before prediction.
- **JSON API** that the page uses and that you can call directly.

## Results

On the 400-image held-out test set (200 pneumonia, 200 normal):

| Metric | Score |
|---|---|
| Accuracy | 83% |
| Sensitivity (pneumonia cases caught) | 83% (166 of 200) |
| Specificity (normal X-rays correctly cleared) | 83% (166 of 200) |

### Limitations

- **Low resolution.** The model sees each X-ray shrunk to 64×64 pixels, so fine detail is lost.
- **Probabilities are squeezed toward 0.5.** Outputs range from about 0.3 to 0.7, so the probability says little about how sure the model is. The page shows only the verdict for this reason.
- **The heatmap is coarse.** It comes from a 4×4 grid (VGG16's last convolutional layer at this input size). On some images it highlights the edges or the "R" orientation marker rather than the lungs, a sign the model has partly learned shortcuts.
- **The non-X-ray check is simple.** It catches colour, blank and badly shaped images, but a grayscale photo of something else will still get a verdict.

## How it works

1. **Check:** the server rejects images that clearly aren't X-rays.
2. **Preprocess:** the image is converted to RGB, resized to 64×64 pixels and scaled to 0–1, matching the training data.
3. **Predict:** the model outputs the probability of pneumonia. Above 0.5 is reported as pneumonia.
4. **Explain:** in the same pass, Grad-CAM measures how much each region of the image pushed the model toward its answer, and the page draws that as a heatmap over the X-ray.

## The model

The classifier uses **transfer learning** from **VGG16**, a CNN pre-trained on ImageNet. The pre-trained convolutional layers are frozen and used as a feature extractor, with a small classification head trained on top:

```
VGG16 (frozen, ImageNet weights)
  → Global Average Pooling
  → Dense(128, ReLU)
  → Dense(64, ReLU)
  → Dense(1, sigmoid)
```

- **Data:** 2,000 training X-rays (1,000 pneumonia, 1,000 normal) and 400 test X-rays, all 64×64. The dataset comes from the Inspirit AI Scholars pneumonia project and is downloaded by `cleaned_script.py`.
- **Loss:** binary cross-entropy
- **Optimizer:** SGD (learning rate 1e-4, momentum 0.9)
- **Training:** 15 epochs, batch size 32, with 10% of the training set held out for validation. The checkpoint with the best validation accuracy is saved, and that saved model is what gets scored on the test set.

`cleaned_script.py` also includes the other approaches explored along the way:

- A fully connected (dense) baseline classifier
- A custom CNN with L2 regularization and dropout
- Transfer learning with VGG19, ResNet50 and DenseNet121 as alternatives to VGG16
- Data augmentation (rotation, shear, scaling, flips) using `imgaug`, including a "field data" test set of deliberately messier images. `imgaug` does not work with NumPy 2, which current TensorFlow requires, so it is not installed by default; these helpers need a separate environment with `numpy<2`.

## Running it

### In GitHub Codespaces (easiest)

Open the repo in a Codespace. The dev container installs everything and starts the app on port 8000; open the forwarded port when prompted.

### Locally

Requires **Python 3.11**. Newer Python releases may not have TensorFlow builds yet. The first install downloads several hundred MB (mostly TensorFlow), so it takes a few minutes.

**Windows (PowerShell):**

```powershell
git clone https://github.com/aadhityamenon/PneumoDetect.git
cd PneumoDetect
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app:app --reload
```

**macOS / Linux:**

```bash
git clone https://github.com/aadhityamenon/PneumoDetect.git
cd PneumoDetect
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn app:app --reload
```

On first launch the app downloads the trained model (`model_new.keras`) from Google Drive. When the terminal shows `Application startup complete`, open http://localhost:8000.

### Using the API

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

- `heatmap` is the Grad-CAM grid (rows top to bottom, 0–1) covering the whole image.
- Images that fail the non-X-ray check get HTTP 422, and unreadable files HTTP 400, with an explanation in `detail`. Uploads are limited to 10 MB.
- `GET /health` reports whether the model has loaded.
- Interactive API docs are at http://localhost:8000/docs.

### Retraining the model

```bash
.venv/bin/python cleaned_script.py       # macOS / Linux
.venv\Scripts\python cleaned_script.py   # Windows
```

This downloads the dataset (about 140 MB), trains the VGG16 model, plots training vs. validation accuracy, saves the best model as `model_new.keras` and reports its test accuracy. Training runs on the CPU and takes a while. Restart the app afterwards and it serves the new model. To deploy it elsewhere, upload it to Google Drive and update `DRIVE_FILE_ID` in `app.py`.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | FastAPI server: loads the model, runs predictions and heatmaps, serves the page and API |
| `static/index.html` | The web page |
| `static/samples/` | Sample X-rays from the test set |
| `cleaned_script.py` | Data loading, augmentation, model definitions and the training pipeline |
| `requirements.txt` | Python dependencies |
| `packages.txt` | System packages for the dev container |
| `.devcontainer/` | Config to run the app in GitHub Codespaces |
| `docs/` | README screenshot |

## Tech stack

Python · TensorFlow / Keras · FastAPI · NumPy · Pillow · scikeras · pandas · Matplotlib / Seaborn · HTML, CSS and JavaScript

Developed in Google Colab.
