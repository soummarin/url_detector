# Malicious URL Detector

A machine learning project for detecting malicious URLs (Phishing, Malware, Spam, Defacement) using various classification algorithms.

## Features
- Multi-class and Binary classification.
- Real-time detection via a web interface.
- Flask backend API.
- Comprehensive data analysis and visualization.

## Project Structure
- `dataset/`: Contains the datasets used for training and testing.
- `interface/`: Frontend files (HTML, CSS, JS).
- `models/`: Pre-trained joblib models and preprocessors.
- `outputs/`: Performance metrics, confusion matrices, and feature importance plots.
- `server.py`: Flask server to handle detection requests.
- `url_detection_project.py`: Core logic for preprocessing and model training.

## How to Run

### Option 1: Local Installation
1. Install dependencies: `pip install -r requirements.txt`.
2. Start the server: `python server.py`.
3. Open `interface/index.html` in your browser.

### Option 2: Docker (Recommended)
1. Build and run with Docker Compose:
   ```bash
   docker-compose up --build
   ```
2. The API will be available at `http://localhost:5000`.

## Results & Visualizations
Below are some of the results generated during model training and evaluation:

### Model Comparison
![Model Comparison](outputs/model_comparison.png)

### Confusion Matrices
![Confusion Matrices](outputs/confusion_matrices.png)

### Feature Importance
![Feature Importance](outputs/feature_importance.png)
