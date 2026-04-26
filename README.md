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
1. Install dependencies: `pip install -r requirements.txt` (if available, or check the imports in `.py` files).
2. Start the server: `python server.py`.
3. Open `interface/index.html` in your browser.
