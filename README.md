# PneumoDetect

A web app that looks at a chest X-ray and predicts whether it shows signs of pneumonia. You upload an image, and a deep-learning model trained on labeled chest X-rays returns a prediction with a confidence score.

> **Note:** This is a student machine-learning project, not a medical device. Its predictions are not a diagnosis and should not be used for clinical decisions.

## How it works

1. **Upload** a chest X-ray (JPG or PNG) in the Streamlit web interface.
2. **Preprocess:** the image is converted to RGB, resized to 64×64 pixels and normalized.
3. **Predict:** a convolutional neural network outputs the probability of pneumonia. Above 0.5 is reported as *Pneumonia detected*; otherwise *Normal*.
4. **Display:** the app shows the result along with the model's confidence.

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
- **Training:** 15 epochs, batch size 32, with 10% of the training set held out for validation. The checkpoint with the best validation accuracy is saved.

`cleaned_script.py` also includes the other approaches explored along the way:

- A fully connected (dense) baseline classifier
- A custom CNN with L2 regularization and dropout
- Transfer learning with VGG19, ResNet50 and DenseNet121 as alternatives to VGG16
- Data augmentation (rotation, shear, scaling, flips) using `imgaug`, including a "field data" test set of deliberately messier images to check how the model holds up on less clean inputs

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app: loads the trained model and serves predictions |
| `cleaned_script.py` | Data loading, augmentation, model definitions and the training pipeline |
| `requirements.txt` | Python dependencies |
| `packages.txt` | System packages needed by OpenCV |
| `.devcontainer/` | Config to run the app in GitHub Codespaces |

## Running it

### In GitHub Codespaces (easiest)

Open the repo in a Codespace. The dev container installs everything and starts the app automatically on port 8501.

### Locally

Requires Python 3.11.

```bash
git clone https://github.com/aadhityamenon/PneumoDetect.git
cd PneumoDetect
pip install -r requirements.txt
streamlit run app.py
```

On first launch, the app downloads the trained model (`model_new.keras`) from Google Drive, then opens in your browser at `http://localhost:8501`.

### Retraining the model

```bash
python cleaned_script.py
```

This downloads the chest X-ray dataset and metadata, trains the VGG16 transfer-learning model, plots training vs. validation accuracy, reports test accuracy and saves the best model as `model.keras`.

## Tech stack

Python · TensorFlow / Keras · Streamlit · scikeras · imgaug · NumPy · pandas · Matplotlib / Seaborn · OpenCV

## Built with

Developed in Google Colab and deployed as a Streamlit app.
