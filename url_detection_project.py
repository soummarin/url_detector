"""
====================================================================
MINI-PROJET — Sécurité des Données 2SC IASD  2025/2026
Détection d'URL Malveillantes basée sur l'IA
--------------------------------------------------------------------
Dataset  : ISCX-URL2016 (features numériques pré-extraites)
Auteur   : Groupe (à compléter)
====================================================================

Dossier dataset attendu : ./dataset/
Scénarios traités : All (Multi-classes), Phishing, Malware, Spam, Defacement
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')           # mode non-interactif
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
import lightgbm as lgb
import joblib

import plotly.graph_objects as go
import plotly.express as px

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️  XGBoost non installé — pip install xgboost")

DATASET_DIR = './dataset'
LABEL_COL = 'URL_Type_obf_Type'
LABEL_COL_FS = 'class'
RANDOM_STATE = 42
TEST_SIZE = 0.20

SCENARIOS = ['All', 'Phishing', 'Malware', 'Spam', 'Defacement']
os.makedirs('outputs', exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHARGEMENT ET PRÉTRAITEMENT
# ─────────────────────────────────────────────────────────────────────────────
def load_dataset(scenario):
    """Charge le fichier principal d'un scénario."""
    path = os.path.join(DATASET_DIR, f'{scenario}.csv')
    df = pd.read_csv(path)
    
    # Dans les datasets binaires, le label s'appelle souvent 'class' ou 'URL_Type_obf_Type'
    label_c = LABEL_COL if LABEL_COL in df.columns else df.columns[-1]
    
    X = df.drop(columns=[label_c])
    y = df[label_c]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = le.classes_
    
    # Les valeurs inf causent des crashs
    X_vals = np.where(np.isinf(X.values.astype(float)), np.nan, X.values.astype(float))

    return X_vals, y_enc, le, classes, X.columns.tolist()


def preprocess(X_train, X_test):
    imputer = SimpleImputer(strategy='median')
    scaler  = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp  = imputer.transform(X_test)

    X_train_sc  = scaler.fit_transform(X_train_imp)
    X_test_sc   = scaler.transform(X_test_imp)

    return X_train_sc, X_test_sc


# ─────────────────────────────────────────────────────────────────────────────
# 2. ENTRAÎNEMENT ET ÉVALUATION DES MODÈLES
# ─────────────────────────────────────────────────────────────────────────────
def build_models():
    return {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=-1),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1),
        'LightGBM': lgb.LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        'MLP': MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=RANDOM_STATE),
        'KNN': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        'Decision Tree': DecisionTreeClassifier(random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
        'SVM': LinearSVC(max_iter=2000, random_state=RANDOM_STATE),
        'AdaBoost': AdaBoostClassifier(n_estimators=50, random_state=RANDOM_STATE),
        'Gaussian NB': GaussianNB()
    }


def evaluate(model, X_test, y_test, classes):
    preds  = model.predict(X_test)
    try:
        probas = model.predict_proba(X_test)
    except AttributeError:
        probas = None

    acc  = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average='weighted', zero_division=0)
    rec  = recall_score(y_test, preds, average='weighted', zero_division=0)
    f1   = f1_score(y_test, preds, average='weighted', zero_division=0)

    # FPR
    cm = confusion_matrix(y_test, preds)
    fpr_list = []
    for i in range(len(classes)):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        TN = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + TP
        FPR_i = FP / (FP + TN) if (FP + TN) > 0 else 0
        fpr_list.append(FPR_i)
    fpr = float(np.mean(fpr_list))

    # ROC-AUC
    try:
        if probas is not None:
            if len(classes) > 2:
                auc = roc_auc_score(y_test, probas, multi_class='ovr', average='weighted')
            else:
                auc = roc_auc_score(y_test, probas[:, 1])
        else:
            auc = np.nan
    except Exception:
        auc = np.nan

    return {'Accuracy': round(acc, 4), 'F1-score': round(f1, 4), 'FPR': round(fpr, 4), 'ROC-AUC': round(auc, 4)}


# ─────────────────────────────────────────────────────────────────────────────
# 3. VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrices(trained_models, X_test, y_test, classes, scenario):
    # Instead of one big figure, we generate individual HTML files per model
    for name, model in trained_models.items():
        preds = model.predict(X_test)
        cm = confusion_matrix(y_test, preds)
        
        # Plotly Heatmap
        fig = go.Figure(data=go.Heatmap(
            z=cm, x=classes, y=classes,
            colorscale='Blues', text=cm, texttemplate="%{text}",
            showscale=True
        ))
        fig.update_layout(
            title=f'Matrice de Confusion — {name} ({scenario})',
            xaxis_title='Classe Prédite',
            yaxis_title='Vraie Classe',
            template='plotly_dark',
            margin=dict(l=40, r=40, t=60, b=40)
        )
        safe_name = name.replace(" ", "_")
        fig.write_html(f'outputs/{scenario}_{safe_name}_confusion_matrix.html')


def plot_model_comparison(results_df, scenario):
    metrics = ['Accuracy', 'F1-score', 'ROC-AUC']
    
    # Restructure dataframe for Plotly Express
    df_melted = results_df[metrics].reset_index().melt(id_vars='index', var_name='Metric', value_name='Score')
    df_melted.rename(columns={'index': 'Model'}, inplace=True)
    
    fig = px.bar(
        df_melted, x='Model', y='Score', color='Metric', barmode='group',
        title=f'Comparaison des Modèles — {scenario}',
        text='Score', template='plotly_dark'
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(yaxis_range=[0, 1.1])
    fig.write_html(f'outputs/{scenario}_model_comparison.html')


def plot_feature_importance(rf_model, feature_names, scenario, top_n=15):
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_values   = [importances[i] for i in indices]

    fig = px.bar(
        x=top_values[::-1], y=top_features[::-1], orientation='h',
        title=f'Top {top_n} Features (Random Forest) — {scenario}',
        labels={'x': 'Importance (Gini)', 'y': 'Features'},
        template='plotly_dark'
    )
    fig.write_html(f'outputs/{scenario}_feature_importance.html')


# ─────────────────────────────────────────────────────────────────────────────
# 4. FEATURE SELECTION — BestFirst & InfoGain
# ─────────────────────────────────────────────────────────────────────────────
def run_feature_selection_experiment(scenario, method_name):
    train_path = os.path.join(DATASET_DIR, f"{scenario}_{method_name}.csv")
    test_path = os.path.join(DATASET_DIR, f"{scenario}_{method_name}_test.csv")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        return None

    df_train = pd.read_csv(train_path)
    df_test  = pd.read_csv(test_path)
    label_c = df_train.columns[-1]

    X_tr = df_train.drop(columns=[label_c]).values
    y_tr = LabelEncoder().fit_transform(df_train[label_c].values)
    X_te = df_test.drop(columns=[label_c]).values
    y_te = df_test[label_c].values.astype(int)

    X_tr = np.where(np.isinf(X_tr.astype(float)), np.nan, X_tr.astype(float))
    X_te = np.where(np.isinf(X_te.astype(float)), np.nan, X_te.astype(float))

    imputer = SimpleImputer(strategy='median')
    X_tr_imp = imputer.fit_transform(X_tr)
    X_te_imp  = imputer.transform(X_te)

    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE)
    rf.fit(X_tr_imp, y_tr)
    preds = rf.predict(X_te_imp)

    acc  = accuracy_score(y_te, preds)
    f1   = f1_score(y_te, preds, average='weighted', zero_division=0)
    return {'Accuracy': round(acc, 4), 'F1-score': round(f1, 4), 'Features': len(df_train.columns)-1}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────
def run_scenario(scenario):
    print(f"\n{'='*70}")
    print(f"🚀  DÉMARRAGE DU SCÉNARIO : {scenario.upper()}")
    print(f"{'='*70}")

    try:
        X, y, le, classes, feature_names = load_dataset(scenario)
    except FileNotFoundError:
        print(f"⚠️  Fichier {scenario}.csv introuvable. Scénario ignoré.")
        return

    print(f"📊  Dataset chargé : {X.shape[0]} lignes, {X.shape[1]} features.")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    
    # On garde le label_encoder pour la sauvegarde
    label_encoder = le
    
    X_train_sc, X_test_sc = preprocess(X_train, X_test)
    models = build_models()

    print("🤖  Entraînement des modèles...")
    results = {}
    trained_models = {}

    for i, (name, model) in enumerate(models.items(), 1):
        print(f"   [{i}/{len(models)}] Entraînement de {name}...", end='', flush=True)
        model.fit(X_train_sc, y_train)
        trained_models[name] = model
        
        # SAUVEGARDE DU MODÈLE POUR LE SERVEUR FLASK
        safe_name = name.replace(" ", "_")
        os.makedirs('models', exist_ok=True)
        joblib.dump(model, f'models/{scenario}_{safe_name}.joblib')
        
        metrics = evaluate(model, X_test_sc, y_test, classes)
        results[name] = metrics
        print(" Terminé ! ✅")

    # Sauvegarde des préprocesseurs pour ce scénario (avec le label_encoder !)
    joblib.dump({'imputer': None, 'scaler': None, 'label_encoder': label_encoder}, f'models/{scenario}_preprocessors.joblib')

    results_df = pd.DataFrame(results).T
    print(results_df.to_string())
    results_df.to_csv(f'outputs/{scenario}_results.csv')

    print("📊  Génération des graphiques...")
    plot_confusion_matrices(trained_models, X_test_sc, y_test, classes, scenario)
    plot_model_comparison(results_df, scenario)
    if 'Random Forest' in trained_models:
        plot_feature_importance(trained_models['Random Forest'], feature_names, scenario)

    print("🔬  Expériences de Feature Selection (Test Externe)...")
    bf_res = run_feature_selection_experiment(scenario, 'BestFirst')
    ig_res = run_feature_selection_experiment(scenario, 'Infogain')
    
    fs_results = {}
    if bf_res: 
        print(f"    - BestFirst ({bf_res['Features']} features) -> Acc: {bf_res['Accuracy']}, F1: {bf_res['F1-score']}")
        fs_results['BestFirst'] = bf_res
    if ig_res: 
        print(f"    - InfoGain ({ig_res['Features']} features) -> Acc: {ig_res['Accuracy']}, F1: {ig_res['F1-score']}")
        fs_results['InfoGain'] = ig_res
    
    import json
    with open(f'outputs/{scenario}_fs_results.json', 'w') as f:
        json.dump(fs_results, f)

    print(f"✅  Scénario {scenario} terminé.")

def main():
    for sc in SCENARIOS:
        run_scenario(sc)
    
    print("\n🎉  Toutes les analyses sont terminées ! Consultez le dossier outputs/")

if __name__ == '__main__':
    main()
