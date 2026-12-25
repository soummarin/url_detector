# DeepGuard: Malicious URL Detection

DeepGuard classifies a URL as benign, defacement, malware, phishing or spam, using 79 features extracted from the URL. It compares 11 algorithms and serves them through a Flask API and a web interface.

![DeepGuard interface](assets/interface_main.png)

## Features

- One 5-class scenario and four binary scenarios
- 11 algorithms, including LightGBM, XGBoost, Random Forest, SVM and an MLP
- Web interface (in French) to scan a URL and compare the models
- Confusion matrices and feature importance for each scenario

## Results

About a quarter of the rows in `dataset/All.csv` have the same features as another row. With a plain random split, 32.5% of the test rows also appear in training, which inflates the scores. `evaluate_no_leakage.py` removes duplicates before splitting.

LightGBM, 5 classes:

| Split | Test rows | Weighted F1 | Mean false-positive rate |
|---|---|---|---|
| **Without duplicates (seed 42)** | 5,391 | **97.6%** | **0.63%** |
| Original split, with duplicates | 7,342 | 98.7% | 0.33% |

With seeds 0 and 1, the F1 without duplicates is 98.1% and 97.6%. Details are in [`outputs/All_no_leakage.json`](outputs/All_no_leakage.json).

The chart below compares the 11 algorithms on the **original split**, so its scores are optimistic.

![Model comparison on the original split](outputs/All_model_comparison.png)

## Architecture

```mermaid
flowchart LR
  A[URL] --> B[79 URL features] --> C[Imputation and scaling] --> D[Selected model] --> E[Flask API] --> F[Web interface]
```

| Path | Content |
|---|---|
| `dataset/` | ISCX-URL2016 feature files |
| `url_detection_project.py` | Preprocessing, training and evaluation |
| `evaluate_no_leakage.py` | LightGBM evaluation without duplicates |
| `models/` | Trained models and preprocessors |
| `outputs/` | Metrics and figures |
| `server.py` | Feature extraction and Flask API |
| `interface/` | Web interface |

## Run it

```bash
pip install -r requirements.txt
python server.py
```

Then open `interface/index.html` in a browser. The API listens on `http://127.0.0.1:5000`.

## Check the results

```bash
python evaluate_no_leakage.py
```

There is no automated test suite yet.

## Limitations

- The dataset dates from 2016, so recent attacks may look different.
- Only LightGBM on the 5-class scenario has been evaluated again without duplicates.
- The feature-selection scores in `outputs/` are not reliable: the training and test files encode the labels differently.
- The features only describe the URL. The page itself is never opened or analyzed.
- `server.py` recomputes the features in Python, so they may differ slightly from the original dataset values.

## Data

ISCX-URL2016, Canadian Institute for Cybersecurity, University of New Brunswick.
