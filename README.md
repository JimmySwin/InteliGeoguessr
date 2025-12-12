# InteliGeoguessr

InteliGeoguessr is a Python-based assistant designed to help solve GeoGuessr-style location puzzles. It combines reverse geocoding, image analysis (deep learning / CV), and rule-based heuristics to predict country- and location-level traits from a single Street View-style image.

This repository contains data, scripts, and models used to analyze images and make location predictions. It is intended for research, experimentation, and as a starting point for building stronger automated GeoGuessr solvers.

## Table of Contents

- Features
- Repository structure
- Quick setup
- Usage examples
	- Run the UI
	- Run a prediction from a script
- Models and training
- Design and components
- Examples
- Testing and validation
- Project roadmap
- Contributing
- License
- Acknowledgements
- Contact

## Features

- Predict country / region traits from a single image using a mix of:
	- Pre-trained and custom image classification models (Keras/TensorFlow).
	- Reverse geocoding for combining address/place hints when available.
	- Rule-based heuristics (road signage, vegetation, language clues, architectural styles).
- Lightweight Flask UI for manual testing and visualization.
- Example scripts for running predictions and calling the model from code.

## Repository structure

Top-level layout (important files and folders):

- `API_calls/` — Example API call scripts (e.g. `API_call_USA.py`).
- `bot_create/` — Scripts to create/train bots/models (e.g. `Create_bot.py`).
- `Bots/` — Saved models used for predictions (Keras `.h5` / `.keras` files).
- `geojson/` — GeoJSON files used for geographic region data (e.g. `USA.geojson`, `switzerland.geojson`).
- `images/` — Image assets (training examples, test images).
- `prediction/` — Prediction helper scripts (e.g. `predict_location_USA_weighted_image.py`).
- `UI/` — Web app (Flask) for interactive testing: `app.py`, `static/`, `templates/`.
- `uploads/` — (runtime) folder to accept uploaded images from the UI.
- `README.md` — This file.

## Quick setup

Note: This snapshot doesn't include a pinned `requirements.txt`. The minimal dependencies below are typical for running and experimenting with the code here.

1. Create and activate a Python virtual environment (recommended):

```bash
# macOS / zsh
python3 -m venv .venv
source .venv/bin/activate
```

2. Install likely dependencies (adjust versions as necessary):

```bash
pip install --upgrade pip
pip install numpy pillow opencv-python tensorflow keras scikit-learn geopy requests flask flask-cors
```

If you prefer, create a `requirements.txt` matching the packages you use and run `pip install -r requirements.txt`.

## Running the UI (interactive)

The repository provides a Flask-based UI in the `UI/` folder. To run it:

```bash
# from repository root
cd UI
python app.py
```

Open your browser at http://127.0.0.1:5000 (or whatever address the app prints). Upload an image and the app will run the prediction pipeline and show results.

## Command-line prediction examples

There are standalone scripts to demonstrate predictions. One example is `prediction/predict_location_USA_weighted_image.py`.

Usage (example):

```bash
python prediction/predict_location_USA_weighted_image.py --image path/to/photo.jpg --model Bots/geoguessr_model_USA_Final.h5
```

Script arguments may vary — inspect the script header or open the file to see supported flags.

## Models

Pretrained / saved model files are included in `Bots/` such as:

- `geoguessr_model_USA_2.h5`
- `geoguessr_model_USA_Final.h5`
- several `Brad*.keras` / `.h5` files

These are Keras-compatible models. You can load them using `tensorflow.keras.models.load_model()` and use them to run image predictions. Example:

```python
from tensorflow.keras.models import load_model
model = load_model('Bots/geoguessr_model_USA_Final.h5')
# then preprocess an image and call model.predict(...)
```

## Training / Creating new bots

The `bot_create/Create_bot.py` file contains code to assemble and train models used in this project. Typical steps to train:

1. Prepare labeled training images and split into train/validation sets.
2. Adjust model architecture and hyperparameters in `Create_bot.py` (or create a new training script).
3. Train locally (GPU recommended for speed) and save the model to `Bots/`.

Be mindful of dataset size, class imbalance, and data augmentation to improve generalization.

## Design & components

High level components:

- Image preprocessing: resizing, normalization, augmentation.
- Model inference: one or more Keras/TensorFlow models producing class probabilities.
- Reverse geocoding / place lookup: combine image cues with geospatial data (geojson files) when available.
- Rule-based heuristics: combine model outputs and heuristics (e.g., sign language detection, vegetation/latitude cues) to improve final guess.
- Aggregation: when multiple models or signals are available, weight and combine them to produce final suggestions.

This hybrid approach (ML + heuristics) aims to be more robust than model-only approaches, especially when dataset coverage is sparse.

## Examples

- Use the UI to upload an image and inspect model confidence distributions.
- Use the prediction script to batch-process images and output CSV results for evaluation.

## Testing and validation

There are no formal test suites included in this snapshot. Suggested quick checks:

- Try the UI with several sample images from `images/`.
- Run the prediction script for a single image and confirm outputs are sensible.
- If you add training code or refactor, add unit tests for preprocessing functions and a small integration test for model loading/prediction.

## Project roadmap / ideas

- Add a `requirements.txt` or `pyproject.toml` with pinned versions for reproducibility.
- Add a small test suite (pytest) for preprocessing and model wrappers.
- Implement an evaluation harness to measure accuracy on labeled test sets.
- Add more geojson region files and automatic lookup logic for precise region inference.

## Contributing

Contributions are welcome. Suggested workflow:

1. Fork the repository and create a feature branch.
2. Add tests for new functionality where appropriate.
3. Open a pull request describing your changes and rationale.

Please keep changes focused and document major design decisions in the PR description.


## Acknowledgements

- This project uses standard open-source ML and CV tools (TensorFlow/Keras, OpenCV, Pillow, etc.).

## Contact

If you have questions, feature requests, or want to collaborate, open an issue or contact the repository owner.

---

Last updated: 2025-12-12
