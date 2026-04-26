import os
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

DATASET_DIR = './dataset'
SCENARIOS = ['All', 'Phishing', 'Malware', 'Spam', 'Defacement']

for scenario in SCENARIOS:
    path = os.path.join(DATASET_DIR, f'{scenario}.csv')
    if os.path.exists(path):
        print(f"Fixing LabelEncoder for {scenario}...")
        df = pd.read_csv(path)
        label_c = 'URL_Type_obf_Type' if 'URL_Type_obf_Type' in df.columns else df.columns[-1]
        
        le = LabelEncoder()
        le.fit(df[label_c])
        
        # Save preprocessor with LabelEncoder
        joblib.dump({'imputer': None, 'scaler': None, 'label_encoder': le}, f'models/{scenario}_preprocessors.joblib')
        print(f"✅ {scenario}_preprocessors.joblib mis à jour.")
    else:
        print(f"⚠️ {path} introuvable.")
