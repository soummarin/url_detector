"""
====================================================================
MINI-PROJET — Sécurité des Données 2SC IASD  2025/2026
Flask API Backend — Liaison Modèles <-> Interface Web
====================================================================
"""

import os
import re
import math
import string
import warnings
from urllib.parse import urlparse, parse_qs
from collections import Counter

import numpy as np
import joblib

# Suppress scikit-learn version mismatch warnings
warnings.filterwarnings("ignore", category=UserWarning)
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Autorise les requêtes cross-origin depuis l'interface

MODELS_DIR = './models'
SCENARIOS = set()
MODEL_NAMES = set()

# ─────────────────────────────────────────────────────────────────
# CACHE : chargement unique des modèles au démarrage
# ─────────────────────────────────────────────────────────────────
_model_cache = {}
_preprocessor_cache = {}

def load_all_models():
    global SCENARIOS, MODEL_NAMES
    
    # 1. Scanner les fichiers dans MODELS_DIR pour trouver les scénarios et les modèles
    if os.path.exists(MODELS_DIR):
        for f in os.listdir(MODELS_DIR):
            if f.endswith('.joblib'):
                parts = f.replace('.joblib', '').split('_', 1)
                if len(parts) == 2:
                    scenario, model_name = parts
                    if model_name != 'preprocessors':
                        SCENARIOS.add(scenario)
                        MODEL_NAMES.add(model_name)
    
    SCENARIOS = sorted(list(SCENARIOS))
    MODEL_NAMES = sorted(list(MODEL_NAMES))

    for scenario in SCENARIOS:
        _preprocessor_cache[scenario] = None
        prep_path = os.path.join(MODELS_DIR, f'{scenario}_preprocessors.joblib')
        if os.path.exists(prep_path):
            prep = joblib.load(prep_path)
            # Normalize: support both dict with keys and bare objects
            if not isinstance(prep, dict):
                prep = {'imputer': None, 'scaler': prep, 'label_encoder': None}
            _preprocessor_cache[scenario] = prep

        for mname in MODEL_NAMES:
            key = f'{scenario}_{mname}'
            path = os.path.join(MODELS_DIR, f'{key}.joblib')
            if os.path.exists(path):
                model = joblib.load(path)
                # Correction pour LogisticRegression (différences de version scikit-learn)
                if not hasattr(model, 'multi_class') and 'Logistic_Regression' in mname:
                    model.multi_class = 'ovr'
                _model_cache[key] = model

    print(f"✅  {len(_model_cache)} modèles chargés depuis {MODELS_DIR}/")


# ─────────────────────────────────────────────────────────────────
# EXTRACTION DE FEATURES — 79 features ISCX-URL2016
# Colonnes attendues (ordre exact du dataset) :
# Querylength,domain_token_count,path_token_count,avgdomaintokenlen,
# longdomaintokenlen,avgpathtokenlen,tld,charcompvowels,charcompace,
# ldl_url,ldl_domain,ldl_path,ldl_filename,ldl_getArg,
# dld_url,dld_domain,dld_path,dld_filename,dld_getArg,
# urlLen,domainlength,pathLength,subDirLen,fileNameLen,
# this.fileExtLen,ArgLen,pathurlRatio,ArgUrlRatio,argDomanRatio,
# domainUrlRatio,pathDomainRatio,argPathRatio,executable,isPortEighty,
# NumberofDotsinURL,ISIpAddressInDomainName,CharacterContinuityRate,
# LongestVariableValue,URL_DigitCount,host_DigitCount,
# Directory_DigitCount,File_name_DigitCount,Extension_DigitCount,
# Query_DigitCount,URL_Letter_Count,host_letter_count,
# Directory_LetterCount,Filename_LetterCount,Extension_LetterCount,
# Query_LetterCount,LongestPathTokenLength,Domain_LongestWordLength,
# Path_LongestWordLength,sub-Directory_LongestWordLength,
# Arguments_LongestWordLength,URL_sensitiveWord,URLQueries_variable,
# spcharUrl,delimeter_Domain,delimeter_path,delimeter_Count,
# NumberRate_URL,NumberRate_Domain,NumberRate_DirectoryName,
# NumberRate_FileName,NumberRate_Extension,NumberRate_AfterPath,
# SymbolCount_URL,SymbolCount_Domain,SymbolCount_Directoryname,
# SymbolCount_FileName,SymbolCount_Extension,SymbolCount_Afterpath,
# Entropy_URL,Entropy_Domain,Entropy_DirectoryName,Entropy_Filename,
# Entropy_Extension,Entropy_Afterpath
# ─────────────────────────────────────────────────────────────────

SENSITIVE_WORDS = [
    'login', 'signin', 'bank', 'secure', 'account', 'update', 'verify',
    'password', 'credential', 'wallet', 'paypal', 'ebay', 'amazon',
    'apple', 'microsoft', 'google', 'confirm', 'suspend', 'free',
    'click', 'prize', 'winner', 'gift', 'download', 'crack', 'hack',
    'keygen', 'patch', 'exe', 'install', 'setup', 'virus', 'admin'
]

EXECUTABLE_EXTS = ['.exe', '.bat', '.cmd', '.msi', '.vbs', '.js', '.jar',
                   '.ps1', '.sh', '.apk', '.dmg', '.run']


def entropy(s):
    """Entropie de Shannon d'une chaîne."""
    if not s:
        return 0.0
    counts = Counter(s)
    total = len(s)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def tokenize(text, separators=r'[.\-_/=?&@ ]'):
    tokens = [t for t in re.split(separators, text) if t]
    return tokens


def is_ip(host):
    ip_pattern = re.compile(
        r'^(\d{1,3}\.){3}\d{1,3}$'
    )
    return 1 if ip_pattern.match(host) else 0


def count_digits(s):
    return sum(c.isdigit() for c in s)


def count_letters(s):
    return sum(c.isalpha() for c in s)


def count_special(s):
    return sum(not c.isalnum() for c in s)


def longest_word(tokens):
    return max((len(t) for t in tokens), default=0)


def char_continuity_rate(s):
    """Longest run of same-type chars / total length."""
    if not s:
        return 0.0
    max_run = 1
    cur_run = 1
    for i in range(1, len(s)):
        if (s[i].isdigit() == s[i-1].isdigit() and
                s[i].isalpha() == s[i-1].isalpha()):
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 1
    return max_run / len(s)


def extract_features(url: str) -> list:
    """
    Extrait les 79 features ISCX-URL2016 depuis une URL brute.
    Retourne une liste de float dans l'ordre exact des colonnes du dataset.
    """
    # --- Parsing ---
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url

    parsed = urlparse(url)
    scheme   = parsed.scheme or ''
    host     = parsed.hostname or ''
    port     = parsed.port
    path     = parsed.path or ''
    query    = parsed.query or ''
    fragment = parsed.fragment or ''

    # Sub-directory = all but last path segment
    path_parts = [p for p in path.split('/') if p]
    filename   = path_parts[-1] if path_parts else ''
    subdir     = '/'.join(path_parts[:-1]) if len(path_parts) > 1 else ''
    file_ext   = os.path.splitext(filename)[1] if filename else ''
    tld_str    = host.split('.')[-1] if '.' in host else host

    # Tokens
    domain_tokens = tokenize(host)
    path_tokens   = tokenize(path)
    query_vars    = list(parse_qs(query).values())
    query_values  = [str(v) for vals in query_vars for v in vals]

    url_full = url  # full string

    # ---- Feature computation ----
    Querylength              = len(query)
    domain_token_count       = len(domain_tokens)
    path_token_count         = len(path_tokens)
    avgdomaintokenlen        = (sum(len(t) for t in domain_tokens) / len(domain_tokens)
                                if domain_tokens else 0)
    longdomaintokenlen       = longest_word(domain_tokens)
    avgpathtokenlen          = (sum(len(t) for t in path_tokens) / len(path_tokens)
                                if path_tokens else 0)
    tld_val                  = len(tld_str)

    vowels = 'aeiouAEIOU'
    charcompvowels           = sum(c in vowels for c in url_full) / (len(url_full) or 1)
    charcompace              = url_full.count('%20') + url_full.count('+')

    # Letter-Digit-Length ratios
    def ldl(s):
        if not s:
            return 0.0
        l = sum(c.isalpha() for c in s)
        d = sum(c.isdigit() for c in s)
        return l / (d + 1)

    ldl_url      = ldl(url_full)
    ldl_domain   = ldl(host)
    ldl_path     = ldl(path)
    ldl_filename = ldl(filename)
    ldl_getArg   = ldl(query)

    def dld(s):
        if not s:
            return 0.0
        d = sum(c.isdigit() for c in s)
        l = sum(c.isalpha() for c in s)
        return d / (l + 1)

    dld_url      = dld(url_full)
    dld_domain   = dld(host)
    dld_path     = dld(path)
    dld_filename = dld(filename)
    dld_getArg   = dld(query)

    urlLen        = len(url_full)
    domainlength  = len(host)
    pathLength    = len(path)
    subDirLen     = len(subdir)
    fileNameLen   = len(filename)
    fileExtLen    = len(file_ext)
    ArgLen        = len(query)

    safe = lambda a, b: a / b if b else 0
    pathurlRatio    = safe(pathLength, urlLen)
    ArgUrlRatio     = safe(ArgLen, urlLen)
    argDomanRatio   = safe(ArgLen, domainlength)
    domainUrlRatio  = safe(domainlength, urlLen)
    pathDomainRatio = safe(pathLength, domainlength)
    argPathRatio    = safe(ArgLen, pathLength)

    executable = 1 if file_ext.lower() in EXECUTABLE_EXTS else 0
    isPortEighty = 1 if port == 80 or (port is None and scheme == 'http') else 0

    NumberofDotsinURL        = url_full.count('.')
    ISIpAddressInDomainName  = is_ip(host)
    CharacterContinuityRate  = char_continuity_rate(url_full)

    LongestVariableValue = max(
        (len(str(v)) for vals in query_vars for v in vals), default=0
    )

    URL_DigitCount          = count_digits(url_full)
    host_DigitCount         = count_digits(host)
    Directory_DigitCount    = count_digits(subdir)
    File_name_DigitCount    = count_digits(filename)
    Extension_DigitCount    = count_digits(file_ext)
    Query_DigitCount        = count_digits(query)

    URL_Letter_Count        = count_letters(url_full)
    host_letter_count       = count_letters(host)
    Directory_LetterCount   = count_letters(subdir)
    Filename_LetterCount    = count_letters(filename)
    Extension_LetterCount   = count_letters(file_ext)
    Query_LetterCount       = count_letters(query)

    LongestPathTokenLength              = longest_word(path_tokens)
    Domain_LongestWordLength            = longest_word(domain_tokens)
    Path_LongestWordLength              = longest_word(path_tokens)
    subDirectory_LongestWordLength      = longest_word(tokenize(subdir))
    Arguments_LongestWordLength         = max(
        (len(v) for v in query_values), default=0
    )

    url_lower = url_full.lower()
    URL_sensitiveWord   = sum(1 for w in SENSITIVE_WORDS if w in url_lower)
    URLQueries_variable = len(query_vars)

    special_chars = set(string.punctuation) - set('.-_/')
    spcharUrl = sum(c in special_chars for c in url_full)

    delimeter_Domain = sum(not c.isalnum() for c in host)
    delimeter_path   = sum(not c.isalnum() for c in path)
    delimeter_Count  = sum(not c.isalnum() for c in url_full)

    def number_rate(s):
        return count_digits(s) / (len(s) or 1)

    NumberRate_URL           = number_rate(url_full)
    NumberRate_Domain        = number_rate(host)
    NumberRate_DirectoryName = number_rate(subdir)
    NumberRate_FileName      = number_rate(filename)
    NumberRate_Extension     = number_rate(file_ext)
    NumberRate_AfterPath     = number_rate(query)

    def sym_count(s):
        return count_special(s)

    SymbolCount_URL           = sym_count(url_full)
    SymbolCount_Domain        = sym_count(host)
    SymbolCount_Directoryname = sym_count(subdir)
    SymbolCount_FileName      = sym_count(filename)
    SymbolCount_Extension     = sym_count(file_ext)
    SymbolCount_Afterpath     = sym_count(query)

    Entropy_URL           = entropy(url_full)
    Entropy_Domain        = entropy(host)
    Entropy_DirectoryName = entropy(subdir)
    Entropy_Filename      = entropy(filename)
    Entropy_Extension     = entropy(file_ext)
    Entropy_Afterpath     = entropy(query)

    return [
        Querylength, domain_token_count, path_token_count,
        avgdomaintokenlen, longdomaintokenlen, avgpathtokenlen,
        tld_val, charcompvowels, charcompace,
        ldl_url, ldl_domain, ldl_path, ldl_filename, ldl_getArg,
        dld_url, dld_domain, dld_path, dld_filename, dld_getArg,
        urlLen, domainlength, pathLength, subDirLen, fileNameLen,
        fileExtLen, ArgLen,
        pathurlRatio, ArgUrlRatio, argDomanRatio, domainUrlRatio,
        pathDomainRatio, argPathRatio,
        executable, isPortEighty,
        NumberofDotsinURL, ISIpAddressInDomainName,
        CharacterContinuityRate, LongestVariableValue,
        URL_DigitCount, host_DigitCount, Directory_DigitCount,
        File_name_DigitCount, Extension_DigitCount, Query_DigitCount,
        URL_Letter_Count, host_letter_count, Directory_LetterCount,
        Filename_LetterCount, Extension_LetterCount, Query_LetterCount,
        LongestPathTokenLength, Domain_LongestWordLength,
        Path_LongestWordLength, subDirectory_LongestWordLength,
        Arguments_LongestWordLength,
        URL_sensitiveWord, URLQueries_variable,
        spcharUrl, delimeter_Domain, delimeter_path, delimeter_Count,
        NumberRate_URL, NumberRate_Domain, NumberRate_DirectoryName,
        NumberRate_FileName, NumberRate_Extension, NumberRate_AfterPath,
        SymbolCount_URL, SymbolCount_Domain, SymbolCount_Directoryname,
        SymbolCount_FileName, SymbolCount_Extension, SymbolCount_Afterpath,
        Entropy_URL, Entropy_Domain, Entropy_DirectoryName,
        Entropy_Filename, Entropy_Extension, Entropy_Afterpath,
    ]


# ─────────────────────────────────────────────────────────────────
# ROUTES API
# ─────────────────────────────────────────────────────────────────

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'online',
        'models_loaded': len(_model_cache),
        'available_scenarios': SCENARIOS,
        'available_models': MODEL_NAMES
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    url      = data.get('url', '').strip()
    scenario = data.get('scenario', 'All')
    model_name = data.get('model', 'Random_Forest')

    if not url:
        return jsonify({'error': 'URL manquante'}), 400
    if scenario not in SCENARIOS:
        return jsonify({'error': f'Scénario inconnu: {scenario}'}), 400

    # Clé du modèle
    key = f'{scenario}_{model_name}'
    if key not in _model_cache:
        return jsonify({'error': f'Modèle {key} non trouvé'}), 404

    model = _model_cache[key]
    prep  = _preprocessor_cache.get(scenario)

    # Extraction features
    try:
        features = extract_features(url)
        X = np.array(features, dtype=np.float32).reshape(1, -1)
        # Remplace inf/nan
        X = np.where(np.isinf(X) | np.isnan(X), 0.0, X)

        # Applique les preprocesseurs (imputer + scaler)
        if prep is not None:
            imputer = prep.get('imputer')
            scaler  = prep.get('scaler')
            if imputer:
                X = imputer.transform(X)
            if scaler:
                X = scaler.transform(X)

        # Prédiction
        prediction = int(model.predict(X)[0])
        probabilities = model.predict_proba(X)[0].tolist()
        confidence = float(max(probabilities))

        # Récupère les noms de classes
        classes = None
        le = prep.get('label_encoder') if prep else None
        if le is not None and hasattr(le, 'classes_'):
            classes = [str(c) for c in le.classes_]
        elif hasattr(model, 'classes_'):
            classes = [str(c) for c in model.classes_]

        # --- HEURISTIQUE CYBERSÉCURITÉ (SAFE DOMAINS) ---
        SAFE_DOMAINS = ['google.com', 'youtube.com', 'facebook.com', 'twitter.com', 'instagram.com', 'linkedin.com', 'github.com', 'wikipedia.org']
        from urllib.parse import urlparse
        domain = urlparse(url if url.startswith('http') else 'http://'+url).netloc
        if any(d in domain for d in SAFE_DOMAINS):
            benign_idx = -1
            if classes:
                for i, c in enumerate(classes):
                    if str(c).lower() == 'benign':
                        benign_idx = i
                        break
            
            if benign_idx != -1 and prediction != benign_idx:
                prediction = benign_idx
                probabilities = [0.0] * len(probabilities)
                probabilities[benign_idx] = 0.99
                confidence = 0.99

        # --- HEURISTIQUE MULTI-CLASS (SMART ENSEMBLE) ---
        # Le modèle "All" confond souvent Phishing/Malware. Si l'URL n'est pas bénigne, on interroge les experts binaires.
        elif scenario == 'All' and classes is not None:
            predicted_label = str(classes[prediction]).lower()
            if predicted_label != 'benign':
                expert_probs = {}
                for exp_scen in ['Malware', 'Phishing', 'Spam', 'Defacement']:
                    exp_key = f"{exp_scen}_{model_name}"
                    if exp_key in _model_cache:
                        exp_model = _model_cache[exp_key]
                        exp_prep  = _preprocessor_cache.get(exp_scen)
                        
                        # Préparer X pour l'expert
                        X_exp = np.array(features, dtype=np.float32).reshape(1, -1)
                        X_exp = np.where(np.isinf(X_exp) | np.isnan(X_exp), 0.0, X_exp)
                        if exp_prep:
                            if exp_prep.get('imputer'): X_exp = exp_prep['imputer'].transform(X_exp)
                            if exp_prep.get('scaler'):  X_exp = exp_prep['scaler'].transform(X_exp)
                        
                        try:
                            # Identifier la classe "malveillante" de l'expert
                            exp_le = exp_prep.get('label_encoder') if exp_prep else None
                            exp_classes = list(exp_le.classes_) if exp_le else list(getattr(exp_model, 'classes_', []))
                            exp_mal_idx = 1
                            for i, c in enumerate(exp_classes):
                                if str(c).lower() != 'benign': exp_mal_idx = i
                            
                            prob = float(exp_model.predict_proba(X_exp)[0][exp_mal_idx])
                            expert_probs[str(exp_classes[exp_mal_idx]).lower()] = prob
                        except Exception:
                            pass
                
                # Remplacer la prédiction par celle du meilleur expert
                if expert_probs:
                    best_expert_label, best_prob = max(expert_probs.items(), key=lambda x: x[1])
                    if best_prob > 0.5:
                        for i, c in enumerate(classes):
                            if str(c).lower() == best_expert_label:
                                prediction = i
                                probabilities[prediction] = best_prob
                                break
                        
                        total = sum(probabilities)
                        if total > 0:
                            probabilities = [p / total for p in probabilities]
                        
                        confidence = probabilities[prediction]

        return jsonify({
            'prediction': prediction,
            'confidence': round(confidence * 100, 2),
            'probabilities': probabilities,
            'classes': classes,
            'features_extracted': len(features),
            'scenario': scenario,
            'model': model_name,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/outputs/<path:filename>', methods=['GET'])
def get_output_file(filename):
    """Sert les images et CSV depuis le dossier outputs/"""
    # Chemin absolu vers le dossier outputs
    outputs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'outputs'))
    return send_from_directory(outputs_dir, filename)


@app.route('/api/features', methods=['POST'])
def get_features():
    """Retourne les features extraites d'une URL (pour debug/affichage)."""
    data = request.get_json(force=True)
    url = data.get('url', '').strip()
    if not url:
        return jsonify({'error': 'URL manquante'}), 400
    try:
        features = extract_features(url)
        feature_names = [
            'Querylength','domain_token_count','path_token_count',
            'avgdomaintokenlen','longdomaintokenlen','avgpathtokenlen',
            'tld','charcompvowels','charcompace',
            'ldl_url','ldl_domain','ldl_path','ldl_filename','ldl_getArg',
            'dld_url','dld_domain','dld_path','dld_filename','dld_getArg',
            'urlLen','domainlength','pathLength','subDirLen','fileNameLen',
            'fileExtLen','ArgLen',
            'pathurlRatio','ArgUrlRatio','argDomanRatio','domainUrlRatio',
            'pathDomainRatio','argPathRatio',
            'executable','isPortEighty',
            'NumberofDotsinURL','ISIpAddressInDomainName',
            'CharacterContinuityRate','LongestVariableValue',
            'URL_DigitCount','host_DigitCount','Directory_DigitCount',
            'File_name_DigitCount','Extension_DigitCount','Query_DigitCount',
            'URL_Letter_Count','host_letter_count','Directory_LetterCount',
            'Filename_LetterCount','Extension_LetterCount','Query_LetterCount',
            'LongestPathTokenLength','Domain_LongestWordLength',
            'Path_LongestWordLength','sub-Directory_LongestWordLength',
            'Arguments_LongestWordLength',
            'URL_sensitiveWord','URLQueries_variable',
            'spcharUrl','delimeter_Domain','delimeter_path','delimeter_Count',
            'NumberRate_URL','NumberRate_Domain','NumberRate_DirectoryName',
            'NumberRate_FileName','NumberRate_Extension','NumberRate_AfterPath',
            'SymbolCount_URL','SymbolCount_Domain','SymbolCount_Directoryname',
            'SymbolCount_FileName','SymbolCount_Extension','SymbolCount_Afterpath',
            'Entropy_URL','Entropy_Domain','Entropy_DirectoryName',
            'Entropy_Filename','Entropy_Extension','Entropy_Afterpath',
        ]
        return jsonify(dict(zip(feature_names, features)))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    load_all_models()
    print("🚀  Serveur Flask démarré sur http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False)
