/**
 * DeepGuard — app.js
 * Appels réels vers le backend Flask (server.py)
 */

const API = 'http://127.0.0.1:5000/api';

// ── DOM refs ──────────────────────────────────────────────────────
const urlInput         = document.getElementById('urlInput');
const analyzeBtn       = document.getElementById('analyzeBtn');
const modelSelect      = document.getElementById('modelSelect');
const searchBox        = document.getElementById('searchBox');
const scannerContainer = document.getElementById('scannerContainer');
const scanLogs         = document.getElementById('scanLogs');
const resultsDashboard = document.getElementById('resultsDashboard');
const resetBtn         = document.getElementById('resetBtn');
const errorBanner      = document.getElementById('errorBanner');
const errorMsg         = document.getElementById('errorMsg');
const serverStatus     = document.getElementById('serverStatus');
const pulseDot         = document.getElementById('pulseDot');

// ── Nav refs ──────────────────────────────────────────────────────
const navItems = document.querySelectorAll('.nav-item');
const tabPanes = document.querySelectorAll('.tab-pane');

// ── Stats refs ────────────────────────────────────────────────────
const compScenarioSelect = document.getElementById('compScenarioSelect');
const confScenarioSelect = document.getElementById('confScenarioSelect');
const confModelSelect    = document.getElementById('confModelSelect');
const featScenarioSelect = document.getElementById('featScenarioSelect');

const frameComparison = document.getElementById('frameComparison');
const frameConfusion  = document.getElementById('frameConfusion');
const frameFeatures   = document.getElementById('frameFeatures');

const verdictCard      = document.getElementById('verdictCard');
const verdictIcon      = document.getElementById('verdictIcon');
const verdictTitle     = document.getElementById('verdictTitle');
const verdictDesc      = document.getElementById('verdictDesc');
const verdictMeta      = document.getElementById('verdictMeta');
const confidenceCircle = document.getElementById('progressStroke');
const confidenceValue  = document.getElementById('confidenceValue');
const modelLabel       = document.getElementById('modelLabel');
const entropyFill      = document.getElementById('entropyFill');
const entropyVal       = document.getElementById('entropyVal');
const numFill          = document.getElementById('numFill');
const numVal           = document.getElementById('numVal');
const lenFill          = document.getElementById('lenFill');
const lenVal           = document.getElementById('lenVal');
const sensFill         = document.getElementById('sensFill');
const sensVal          = document.getElementById('sensVal');
const probaChart       = document.getElementById('probaChart');

// ── Attack type config ─────────────────────────────────────────────
const VERDICT_MAP = {
    benign:      { title: 'SAFE / BÉNIN',        desc: 'Cette URL est légitime. Aucun comportement malveillant détecté.', icon: 'fa-circle-check',      colorClass: 'status-safe',     hex: '#00ff88' },
    phishing:    { title: 'PHISHING DÉTECTÉ',     desc: 'Tentative d\'hameçonnage — ce site tente de voler vos identifiants.', icon: 'fa-hook',           colorClass: 'status-phishing', hex: '#ff8c00' },
    malware:     { title: 'MALWARE DÉTECTÉ',      desc: 'Distribution de code malveillant — risque d\'infection élevé.',  icon: 'fa-bug',               colorClass: 'status-danger',   hex: '#ff2a5f' },
    spam:        { title: 'SPAM DÉTECTÉ',         desc: 'Lien publicitaire indésirable ou frauduleux.',                   icon: 'fa-envelope-open-text', colorClass: 'status-spam',     hex: '#c084fc' },
    defacement:  { title: 'DEFACEMENT DÉTECTÉ',   desc: 'Page web compromise ou modifiée de manière malveillante.',       icon: 'fa-skull',              colorClass: 'status-danger',   hex: '#ff2a5f' },
    unknown:     { title: 'RÉSULTAT INCONNU',     desc: 'Impossible de déterminer la nature de cette URL.',               icon: 'fa-circle-question',    colorClass: '',                hex: '#7a9ab5' },
};

// Couleurs des barres de probabilité
const CHART_COLORS = ['#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6'];

// ── Navigation Logic ──────────────────────────────────────────────
navItems.forEach(item => {
    item.addEventListener('click', () => {
        // Remove active class from all nav items and tabs
        navItems.forEach(nav => nav.classList.remove('active'));
        tabPanes.forEach(tab => tab.classList.remove('active'));

        // Add active class to clicked item and corresponding tab
        item.classList.add('active');
        const targetTabId = item.getAttribute('data-target');
        document.getElementById(targetTabId).classList.add('active');
    });
});

// ── Stats Iframes Logic ────────────────────────────────────────────
function updateStatsFrame(frameElement, scenario, type, model = null) {
    // type can be 'model_comparison', 'confusion_matrix', 'feature_importance'
    if (type === 'confusion_matrix' && model) {
        const safeModel = model.replace(/ /g, "_");
        frameElement.src = `${API}/outputs/${scenario}_${safeModel}_${type}.html`;
    } else {
        frameElement.src = `${API}/outputs/${scenario}_${type}.html`;
    }
}

[compScenarioSelect, confScenarioSelect, featScenarioSelect, confModelSelect].forEach((select) => {
    if (!select) return;
    select.addEventListener('change', (e) => {
        if (select.id === 'compScenarioSelect') updateStatsFrame(frameComparison, compScenarioSelect.value, 'model_comparison');
        if (select.id === 'confScenarioSelect' || select.id === 'confModelSelect') {
            updateStatsFrame(frameConfusion, confScenarioSelect.value, 'confusion_matrix', confModelSelect.value);
        }
        if (select.id === 'featScenarioSelect') {
            updateStatsFrame(frameFeatures, featScenarioSelect.value, 'feature_importance');
            updateFeatureSelectionTable(featScenarioSelect.value);
        }
    });
});

async function updateFeatureSelectionTable(scenario) {
    const tableBody = document.getElementById('fsTableBody');
    if (!tableBody) return;
    
    try {
        const res = await fetch(`${API}/outputs/${scenario}_fs_results.json`);
        if (!res.ok) throw new Error();
        const data = await res.json();
        
        tableBody.innerHTML = '';
        if (Object.keys(data).length === 0) {
            tableBody.innerHTML = '<tr><td colspan="4">Aucun résultat disponible pour ce scénario.</td></tr>';
            return;
        }

        for (const [method, resObj] of Object.entries(data)) {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>${method}</strong></td>
                <td>${resObj.Features}</td>
                <td>${(resObj.Accuracy * 100).toFixed(2)}%</td>
                <td>${(resObj['F1-score'] * 100).toFixed(2)}%</td>
            `;
            tableBody.appendChild(tr);
        }
    } catch (e) {
        tableBody.innerHTML = '<tr><td colspan="4">Données non générées pour ce scénario.</td></tr>';
    }
}

// ── Health check au chargement ────────────────────────────────────
async function checkServer() {
    try {
        const res = await fetch(`${API}/health`, { signal: AbortSignal.timeout(3000) });
        if (res.ok) {
            const data = await res.json();
            serverStatus.textContent = `${data.models_loaded} modèles actifs — Serveur en ligne`;
            pulseDot.classList.remove('offline');
            
            // Populer dynamiquement la liste de modèles (Scénario + Modèle) pour le Scanner
            modelSelect.innerHTML = '';
            
            // Populer dynamiquement les listes des statistiques
            compScenarioSelect.innerHTML = '';
            confScenarioSelect.innerHTML = '';
            featScenarioSelect.innerHTML = '';
            confModelSelect.innerHTML = '';

            data.available_scenarios.forEach(scen => {
                const optName = scen === 'All' ? 'All (Multi-classes)' : scen;
                compScenarioSelect.appendChild(new Option(optName, scen));
                confScenarioSelect.appendChild(new Option(optName, scen));
                featScenarioSelect.appendChild(new Option(optName, scen));

                // Pour le scanner
                data.available_models.forEach(mod => {
                    const opt = document.createElement('option');
                    opt.value = `${scen}|${mod}`;
                    opt.textContent = `[${optName}] — ${mod.replace(/_/g, ' ')}`;
                    modelSelect.appendChild(opt);
                });
            });

            // Populer les modèles pour les matrices
            data.available_models.forEach(mod => {
                const displayName = mod.replace(/_/g, ' ');
                confModelSelect.appendChild(new Option(displayName, mod));
            });

            // Charger les iframes par défaut
            if (data.available_scenarios.length > 0) {
                const firstScen = data.available_scenarios[0];
                const firstMod = 'Random Forest';
                updateStatsFrame(frameComparison, firstScen, 'model_comparison');
                updateStatsFrame(frameConfusion, firstScen, 'confusion_matrix', firstMod);
                updateStatsFrame(frameFeatures, firstScen, 'feature_importance');
                updateFeatureSelectionTable(firstScen);
            }
            
        } else {
            throw new Error();
        }
    } catch {
        serverStatus.textContent = 'Serveur hors-ligne — lancez server.py';
        pulseDot.classList.add('offline');
    }
}
checkServer();

// ── Example chips ─────────────────────────────────────────────────
document.querySelectorAll('.example-chip').forEach(chip => {
    chip.addEventListener('click', () => {
        urlInput.value = chip.dataset.url;
        urlInput.focus();
    });
});

// ── Analyze ───────────────────────────────────────────────────────
analyzeBtn.addEventListener('click', startAnalysis);
urlInput.addEventListener('keydown', e => { if (e.key === 'Enter') startAnalysis(); });

async function startAnalysis() {
    const url = urlInput.value.trim();
    if (!url) {
        urlInput.style.outline = '2px solid var(--danger)';
        setTimeout(() => urlInput.style.outline = '', 1500);
        return;
    }

    // Hide error, show scanner
    errorBanner.classList.add('hidden');
    resultsDashboard.classList.add('hidden');
    searchBox.classList.add('hidden');
    scannerContainer.classList.remove('hidden');
    scanLogs.innerHTML = '';

    const val = modelSelect.value || '';
    const [scenario, model] = val.includes('|') ? val.split('|') : ['All', 'Random_Forest'];

    const logs = [
        '> Connexion au backend Flask...',
        '> Extraction lexicale — 79 features ISCX-URL2016...',
        `> Calcul entropie domaine / ratios caractères...`,
        '> Détection adresses IP, ports, mots sensibles...',
        `> Inférence — Modèle : ${model.replace('_', ' ')} / Scénario : ${scenario}`,
        '> Calcul probabilités multi-classes...',
        '> Résultat en cours de finalisation...',
    ];

    // Affiche les logs progressivement pendant que la requête part
    const logPromise = showLogs(logs);

    try {
        const [, result] = await Promise.all([logPromise, callPredict(url)]);
        scannerContainer.classList.add('hidden');
        searchBox.classList.remove('hidden');
        renderResults(result, url);
    } catch (err) {
        scannerContainer.classList.add('hidden');
        searchBox.classList.remove('hidden');
        showError(err.message || 'Erreur de connexion. Assurez-vous que server.py est lancé.');
    }
}

// ── API call ──────────────────────────────────────────────────────
async function callPredict(url) {
    const val = modelSelect.value || '';
    const [scenario, model] = val.includes('|') ? val.split('|') : ['All', 'Random_Forest'];
    const body = {
        url:      url,
        scenario: scenario,
        model:    model,
    };

    let res;
    try {
        res = await fetch(`${API}/predict`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify(body),
            signal:  AbortSignal.timeout(15000),
        });
    } catch {
        throw new Error('Impossible de joindre le serveur Flask (http://127.0.0.1:5000). Lancez server.py.');
    }

    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Erreur serveur');
    return data;
}

// Récupère aussi les features brutes pour l'affichage
async function callFeatures(url) {
    try {
        const res = await fetch(`${API}/features`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify({ url }),
            signal:  AbortSignal.timeout(5000),
        });
        return res.ok ? await res.json() : {};
    } catch { return {}; }
}

// ── Render results ────────────────────────────────────────────────
async function renderResults(data, url) {
    // Identifie le type de verdict
    const classes  = data.classes || [];
    const predIdx  = data.prediction;
    const predName = (classes[predIdx] || 'unknown').toLowerCase().trim();

    const verdictKey = Object.keys(VERDICT_MAP).find(k => predName.includes(k)) || 'unknown';
    const verdict    = VERDICT_MAP[verdictKey];

    // Verdict card
    verdictCard.className = `card verdict-card ${verdict.colorClass}`;
    verdictIcon.className = `fa-solid ${verdict.icon}`;
    verdictIcon.style.color = verdict.hex;
    verdictTitle.textContent = verdict.title;
    verdictTitle.style.color  = verdict.hex;
    verdictDesc.textContent   = verdict.desc;
    verdictMeta.textContent   =
        `Scénario: ${data.scenario} | Modèle: ${data.model.replace('_',' ')} | Features: ${data.features_extracted}`;

    // Confidence circle
    const conf = data.confidence;
    confidenceValue.textContent = conf.toFixed(1) + '%';
    confidenceCircle.style.stroke = verdict.hex;
    modelLabel.textContent = `${data.model.replace(/_/g,' ')} — ${data.scenario}`;
    setTimeout(() => {
        confidenceCircle.style.strokeDashoffset = 283 - (283 * conf / 100);
    }, 100);

    // Features brutes depuis le serveur
    const feats = await callFeatures(url);

    // Entropy_Domain (0–1 normalisé sur max 4 bits)
    const entVal = feats['Entropy_Domain'] != null ? feats['Entropy_Domain'] : 0;
    const entNorm = Math.min(entVal / 4, 1);
    entropyVal.textContent = entVal.toFixed(3);
    setTimeout(() => {
        entropyFill.style.width = `${entNorm * 100}%`;
        entropyFill.style.background = verdict.hex;
    }, 300);

    // NumberRate_URL
    const numRate = feats['NumberRate_URL'] != null ? feats['NumberRate_URL'] : 0;
    numVal.textContent = (numRate * 100).toFixed(1) + '%';
    setTimeout(() => {
        numFill.style.width = `${Math.min(numRate * 100 * 5, 100)}%`;
        numFill.style.background = verdict.hex;
    }, 350);

    // URL Length
    const urlLen = feats['urlLen'] != null ? feats['urlLen'] : url.length;
    lenVal.textContent = urlLen;
    setTimeout(() => {
        lenFill.style.width = `${Math.min(urlLen / 200 * 100, 100)}%`;
        lenFill.style.background = verdict.hex;
    }, 400);

    // Sensitive words
    const sensW = feats['URL_sensitiveWord'] != null ? feats['URL_sensitiveWord'] : 0;
    sensVal.textContent = sensW;
    setTimeout(() => {
        sensFill.style.width = `${Math.min(sensW / 5 * 100, 100)}%`;
        sensFill.style.background = verdict.hex;
    }, 450);

    // Probability bars
    renderProbaChart(data.probabilities || [], classes, verdict.hex);

    resultsDashboard.classList.remove('hidden');
}

function renderProbaChart(probabilities, classes, accentColor) {
    probaChart.innerHTML = '';
    if (!probabilities.length) return;

    probabilities.forEach((prob, i) => {
        const label = (classes[i] || `Class ${i}`).toUpperCase();
        const pct   = (prob * 100).toFixed(1);
        const color = CHART_COLORS[i % CHART_COLORS.length];
        const isTop = prob === Math.max(...probabilities);

        const row = document.createElement('div');
        row.className = 'proba-bar-row';
        row.innerHTML = `
            <span class="proba-class-name">${label}</span>
            <div class="proba-outer">
                <div class="proba-inner"
                     style="width:0%;background:${isTop ? accentColor : color}"
                     data-target="${pct}">
                    ${pct > 12 ? pct + '%' : ''}
                </div>
            </div>
            <span class="proba-pct" style="color:${isTop ? accentColor : 'var(--muted)'}">${pct}%</span>
        `;
        probaChart.appendChild(row);
    });

    // Animate bars
    setTimeout(() => {
        probaChart.querySelectorAll('.proba-inner').forEach(bar => {
            bar.style.width = bar.dataset.target + '%';
        });
    }, 200);
}

// ── Error display ─────────────────────────────────────────────────
function showError(msg) {
    errorMsg.textContent = msg;
    errorBanner.classList.remove('hidden');
}

// ── Reset ─────────────────────────────────────────────────────────
resetBtn.addEventListener('click', () => {
    resultsDashboard.classList.add('hidden');
    errorBanner.classList.add('hidden');
    urlInput.value = '';

    // Reset UI
    verdictCard.className = 'card verdict-card';
    confidenceCircle.style.strokeDashoffset = 283;
    confidenceCircle.style.stroke = 'var(--primary)';
    [entropyFill, numFill, lenFill, sensFill].forEach(f => f.style.width = '0%');
    probaChart.innerHTML = '';
    checkServer();
});

// ── Utilities ─────────────────────────────────────────────────────
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

async function showLogs(logs) {
    for (const text of logs) {
        await sleep(400 + Math.random() * 300);
        const p = document.createElement('p');
        p.className = 'log-line';
        p.textContent = text;
        scanLogs.appendChild(p);
        scanLogs.scrollTop = scanLogs.scrollHeight;
    }
    await sleep(400);
}
