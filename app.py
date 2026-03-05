"""
AgriConnect - Application Streamlit de Diagnostic Maladies Tomate
Interface utilisateur principale pour les agriculteurs
"""

import streamlit as st
import json
import numpy as np
from pathlib import Path
from PIL import Image
import io
import base64
from datetime import datetime

# ─── CONFIG PAGE ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AgriConnect - Diagnostic Maladies Tomate",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS PERSONNALISÉ ──────────────────────────────────────────────────────────

st.markdown("""
<style>
/* Import Google Fonts */
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@300;400;500;600&display=swap');

/* Variables */
:root {
    --green-dark: #1a4a2e;
    --green-mid: #2d7a4f;
    --green-light: #4caf73;
    --green-pale: #e8f5e9;
    --gold: #c8a84b;
    --red-alert: #c0392b;
    --orange-warn: #d35400;
    --cream: #fafaf5;
    --dark-text: #1a1a1a;
}

/* Reset général */
.stApp {
    background: var(--cream);
    font-family: 'DM Sans', sans-serif;
}

/* Header principal */
.main-header {
    background: linear-gradient(135deg, var(--green-dark) 0%, var(--green-mid) 60%, var(--green-light) 100%);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}

.main-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 70%);
    border-radius: 50%;
}

.main-header::after {
    content: '🌿';
    position: absolute;
    right: 2rem;
    top: 50%;
    transform: translateY(-50%);
    font-size: 5rem;
    opacity: 0.15;
}

.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.8rem;
    font-weight: 900;
    color: white;
    margin: 0;
    line-height: 1.1;
}

.main-subtitle {
    font-family: 'DM Sans', sans-serif;
    font-size: 1.1rem;
    color: rgba(255,255,255,0.85);
    margin-top: 0.5rem;
    font-weight: 300;
}

.badge {
    display: inline-block;
    background: var(--gold);
    color: var(--green-dark);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.75rem;
}

/* Cards résultat */
.result-card {
    background: white;
    border-radius: 16px;
    padding: 1.75rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    border-left: 5px solid;
    margin-bottom: 1rem;
}

.disease-name {
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0 0 0.3rem 0;
}

.disease-pathogen {
    font-size: 0.85rem;
    color: #666;
    font-style: italic;
    margin-bottom: 1rem;
}

.confidence-bar-wrapper {
    margin: 1rem 0;
}

.confidence-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.85rem;
    margin-bottom: 4px;
    font-weight: 500;
}

.confidence-bar {
    height: 10px;
    background: #eee;
    border-radius: 5px;
    overflow: hidden;
}

.confidence-fill {
    height: 100%;
    border-radius: 5px;
    transition: width 1s ease;
}

/* Urgency badges */
.urgency-critical {
    background: #fde8e8;
    color: #c0392b;
    border: 1px solid #f5b7b7;
    padding: 8px 16px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.9rem;
}

.urgency-urgent {
    background: #fef9e7;
    color: #d35400;
    border: 1px solid #f9e79f;
    padding: 8px 16px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.9rem;
}

.urgency-moderate {
    background: #eafaf1;
    color: #1e8449;
    border: 1px solid #a9dfbf;
    padding: 8px 16px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.9rem;
}

.urgency-none {
    background: #eafaf1;
    color: #1e8449;
    border: 1px solid #a9dfbf;
    padding: 8px 16px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.9rem;
}

/* Section traitement */
.treatment-section {
    background: white;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}

.treatment-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--green-dark);
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--green-pale);
}

.treatment-item {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    padding: 8px 0;
    border-bottom: 1px solid #f0f0f0;
    font-size: 0.9rem;
    line-height: 1.5;
}

.treatment-item:last-child {
    border-bottom: none;
}

.symptom-tag {
    display: inline-block;
    background: #fff3e0;
    color: #e65100;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.8rem;
    margin: 3px;
    border: 1px solid #ffe0b2;
}

/* Top3 mini cards */
.top3-card {
    background: white;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 1px 6px rgba(0,0,0,0.06);
    font-size: 0.9rem;
}

/* Stats cards sidebar */
.stat-card {
    background: var(--green-pale);
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    margin-bottom: 0.75rem;
}

.stat-number {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--green-dark);
    display: block;
}

.stat-label {
    font-size: 0.8rem;
    color: #555;
}

/* Upload zone */
.upload-hint {
    background: var(--green-pale);
    border: 2px dashed var(--green-mid);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
    color: var(--green-dark);
    font-size: 0.9rem;
}

/* Footer */
.footer {
    text-align: center;
    padding: 1.5rem;
    color: #888;
    font-size: 0.8rem;
    margin-top: 2rem;
    border-top: 1px solid #eee;
}

/* Animations */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

.animate-in {
    animation: fadeInUp 0.5s ease forwards;
}

/* Override Streamlit */
.stButton > button {
    background: linear-gradient(135deg, var(--green-dark), var(--green-mid));
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.75rem 2rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    width: 100%;
    transition: all 0.2s ease;
    box-shadow: 0 4px 12px rgba(29, 74, 46, 0.3);
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(29, 74, 46, 0.4);
}

h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--green-dark) !important;
}
</style>
""", unsafe_allow_html=True)


# ─── FONCTIONS UTILITAIRES ─────────────────────────────────────────────────────

@st.cache_data
def load_disease_info():
    """Charge les infos maladies depuis JSON"""
    # Chercher disease_info.json à la racine ou dans data/
    for candidate in [Path("disease_info.json"), Path("data/disease_info.json")]:
        if candidate.exists():
            with open(candidate, 'r', encoding='utf-8') as f:
                return json.load(f)
    return {}


@st.cache_resource
def load_model():
    """Charge le modèle TF (avec cache)"""
    try:
        import tensorflow as tf
        for model_path in ["model/tomato_disease_model.h5", "model/tomato_disease_model.keras"]:
            if Path(model_path).exists():
                model = tf.keras.models.load_model(model_path)
                return model, True
        return None, False
    except Exception as e:
        st.sidebar.warning(f"TF non disponible: {e}")
        return None, False


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Prétraite image pour inférence"""
    image = image.resize((224, 224)).convert('RGB')  # Correction: resize à 224x224
    img_array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)


CLASS_NAMES = [
    'bacterial_spot', 'early_blight', 'healthy', 'late_blight',
    'leaf_mold', 'mosaic_virus', 'septoria_leaf_spot',
    'target_spot', 'twospotted_spider_mite', 'yellow_leaf_curl_virus'
]


def predict(model, image: Image.Image) -> dict:
    """Effectue la prédiction"""
    img_array = preprocess_image(image)
    predictions = model.predict(img_array, verbose=0)[0]
    predicted_idx = int(np.argmax(predictions))
    
    top3_idx = np.argsort(predictions)[::-1][:3]
    top3 = [{"class": CLASS_NAMES[i], "confidence": float(predictions[i])} for i in top3_idx]
    
    return {
        "predicted_class": CLASS_NAMES[predicted_idx],
        "confidence": float(predictions[predicted_idx]),
        "top3": top3
    }


def demo_predict(image: Image.Image) -> dict:
    """Simulation prédiction pour démo (sans modèle entraîné)"""
    import random
    random.seed(int(image.size[0]) + int(image.size[1]))
    
    # Simuler une prédiction réaliste
    classes_weights = {
        'bacterial_spot': 0.12, 'early_blight': 0.15, 'healthy': 0.15,
        'late_blight': 0.10, 'leaf_mold': 0.08, 'mosaic_virus': 0.08,
        'septoria_leaf_spot': 0.10, 'target_spot': 0.09,
        'twospotted_spider_mite': 0.07, 'yellow_leaf_curl_virus': 0.06
    }
    
    selected = random.choices(CLASS_NAMES, weights=list(classes_weights.values()), k=1)[0]
    confidence = random.uniform(0.72, 0.95)
    
    remaining = 1 - confidence
    others = [c for c in CLASS_NAMES if c != selected]
    random.shuffle(others)
    
    top3 = [{"class": selected, "confidence": confidence}]
    top3.append({"class": others[0], "confidence": remaining * 0.65})
    top3.append({"class": others[1], "confidence": remaining * 0.25})
    
    return {"predicted_class": selected, "confidence": confidence, "top3": top3}


def get_urgency_html(urgency: str) -> str:
    urgency_map = {
        "critical": ("🚨 URGENCE CRITIQUE - Agissez immédiatement !", "urgency-critical"),
        "urgent": ("⚠️ URGENT - Traitement rapide requis", "urgency-urgent"),
        "moderate": ("ℹ️ Modéré - Traitement sous 3-5 jours", "urgency-moderate"),
        "none": ("✅ Aucune action requise", "urgency-none"),
    }
    text, css_class = urgency_map.get(urgency, ("Info", "urgency-moderate"))
    return f'<div class="{css_class}">{text}</div>'


def render_result(prediction: dict, disease_info: dict):
    """Affiche le résultat complet du diagnostic"""
    
    pred_class = prediction["predicted_class"]
    confidence = prediction["confidence"]
    info = disease_info.get(pred_class, {})
    
    if not info:
        st.error("Informations sur la maladie non disponibles.")
        return
    
    color = info.get("color", "#27ae60")
    
    # ── Carte principale résultat ──
    st.markdown(f"""
    <div class="result-card animate-in" style="border-color: {color};">
        <div class="disease-name" style="color: {color};">{info.get('name_fr', pred_class)}</div>
        <div class="disease-pathogen">{info.get('name_ar', '')} — <em>{info.get('pathogen', 'N/A')}</em></div>
        
        <div class="confidence-bar-wrapper">
            <div class="confidence-label">
                <span>Confiance de la prédiction</span>
                <span style="color: {color}; font-weight: 700;">{confidence*100:.1f}%</span>
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: {confidence*100}%; background: {color};"></div>
            </div>
        </div>
        
        {get_urgency_html(info.get('urgency', 'moderate'))}
    </div>
    """, unsafe_allow_html=True)
    
    # ── Description ──
    with st.expander("📋 Description & Symptômes", expanded=True):
        st.markdown(f"**Description :** {info.get('description', '')}")
        st.markdown(f"**Conditions favorables :** {info.get('conditions', '')}")
        
        symptoms = info.get("symptoms", [])
        if symptoms:
            st.markdown("**Symptômes caractéristiques :**")
            cols = st.columns(2)
            for i, symptom in enumerate(symptoms):
                with cols[i % 2]:
                    st.markdown(f"""<span class="symptom-tag">🔍 {symptom}</span>""", unsafe_allow_html=True)
    
    # ── Traitements ──
    treatment = info.get("treatment", {})
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="treatment-section">
            <div class="treatment-title">🌿 Traitement Bio</div>
        """, unsafe_allow_html=True)
        for item in treatment.get("bio", ["Aucun traitement bio disponible"]):
            st.markdown(f"""<div class="treatment-item"><span>🟢</span> {item}</div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="treatment-section">
            <div class="treatment-title">💊 Traitement Chimique</div>
        """, unsafe_allow_html=True)
        for item in treatment.get("chimique", ["Consultez un agronome"]):
            st.markdown(f"""<div class="treatment-item"><span>🔵</span> {item}</div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="treatment-section">
            <div class="treatment-title">🛡️ Prévention</div>
        """, unsafe_allow_html=True)
        for item in treatment.get("prevention", []):
            st.markdown(f"""<div class="treatment-item"><span>⚪</span> {item}</div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    # ── Top 3 ──
    st.markdown("### 📊 Top 3 Diagnostics Possibles")
    for i, pred in enumerate(prediction["top3"]):
        p_info = disease_info.get(pred["class"], {})
        p_name = p_info.get("name_fr", pred["class"])
        p_color = p_info.get("color", "#888")
        rank_emoji = ["🥇", "🥈", "🥉"][i]
        
        st.markdown(f"""
        <div class="top3-card">
            <span>{rank_emoji} <strong style="color: {p_color};">{p_name}</strong></span>
            <span style="color: {p_color}; font-weight: 700;">{pred['confidence']*100:.1f}%</span>
        </div>
        """, unsafe_allow_html=True)


# ─── SIDEBAR ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem 0;">
            <span style="font-size: 3rem;">🌱</span>
            <h2 style="font-family: 'Playfair Display', serif; color: #1a4a2e; margin: 0.5rem 0;">AgriConnect</h2>
            <p style="color: #666; font-size: 0.85rem;">Assistant Agricole Intelligent</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Stats
        st.markdown("### 📈 Statistiques du Modèle")
        
        metrics_path = Path("model/training_metrics.json")
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
            acc = metrics.get("test_accuracy", 0)
            top3 = metrics.get("test_top3_accuracy", 0)
        else:
            acc, top3 = None, None
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="stat-card">
                <span class="stat-number">{'N/A' if acc is None else f'{acc*100:.0f}%'}</span>
                <span class="stat-label">Précision</span>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="stat-card">
                <span class="stat-number">{'N/A' if top3 is None else f'{top3*100:.0f}%'}</span>
                <span class="stat-label">Top-3 Acc.</span>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="stat-card">
            <span class="stat-number">10</span>
            <span class="stat-label">Classes (maladies + sain)</span>
        </div>
        <div class="stat-card">
            <span class="stat-number">22K</span>
            <span class="stat-label">Images d'entraînement</span>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Statut modèle
        st.markdown("### 🤖 Statut du Modèle")
        model_exists = Path("model/tomato_disease_model.h5").exists() or Path("model/tomato_disease_model.keras").exists()
        if model_exists:
            st.success("✅ Modèle chargé et prêt")
        else:
            st.warning("⚠️ Mode démonstration\n\nEntraînez d'abord le modèle avec:\n```\npython model/train.py --data_dir /path/dataset\n```")
        
        st.divider()
        
        # Guide utilisation
        with st.expander("📖 Guide d'utilisation"):
            st.markdown("""
            1. **Prenez une photo** de la feuille malade
            2. **Uploadez l'image** dans la zone prévue
            3. **Cliquez sur Analyser** 
            4. **Consultez le diagnostic** et les recommandations
            
            **Conseils pour meilleurs résultats :**
            - Fond clair ou sombre uniforme
            - Feuille bien visible, pas de flou
            - Éclairage naturel idéal
            - Zoom sur la zone symptomatique
            """)
        
        with st.expander("🌍 Langues supportées"):
            st.markdown("🇫🇷 Français — 🇸🇦 العربية — 🇲🇦 الدارجة\n\n*Version SMS/vocal multilingue disponible dans AgriConnect Pro*")
        
        st.markdown("""
        <div class="footer">
            AgriConnect © 2026 | Rab'Hacks<br>
            <em>Révolutionner l'agriculture africaine</em>
        </div>
        """, unsafe_allow_html=True)


# ─── PAGES ─────────────────────────────────────────────────────────────────────

def page_diagnostic():
    """Page principale de diagnostic"""
    
    disease_info = load_disease_info()
    model, model_loaded = load_model()
    
    # Header
    st.markdown("""
    <div class="main-header">
        <div class="main-title">🔬 Diagnostic Maladies</div>
        <div class="main-subtitle">Intelligence Artificielle pour la santé de vos cultures de tomate</div>
        <div class="badge">🏆 Rab'Hacks 2026 — AgriConnect</div>
    </div>
    """, unsafe_allow_html=True)
    
    if not model_loaded:
        st.info("ℹ️ **Mode Démonstration** : Le modèle n'est pas encore entraîné. Les prédictions sont simulées pour la démonstration. Suivez le guide d'entraînement dans la sidebar.")
    
    # Zone upload
    col_upload, col_result = st.columns([1, 1.5], gap="large")
    
    with col_upload:
        st.markdown("### 📸 Charger une Image")
        
        st.markdown("""
        <div class="upload-hint">
            📷 Uploadez une photo de votre feuille de tomate<br>
            <small>Format: JPG, PNG, WEBP • Max: 10MB</small>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choisir une image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Image uploadée", use_container_width=True)
            
            st.markdown(f"""
            <small style="color: #888;">
            📐 Taille: {image.size[0]}×{image.size[1]}px | 
            🎨 Mode: {image.mode} | 
            📅 {datetime.now().strftime('%d/%m/%Y %H:%M')}
            </small>
            """, unsafe_allow_html=True)
            
            analyze_btn = st.button("🔍 Analyser l'Image", type="primary")
        else:
            analyze_btn = False
            
            # Exemples visuels classes
            st.markdown("#### 🌿 Classes détectables:")
            classes_display = {
                "🟢 Sain": "healthy",
                "🔴 Mildiou": "late_blight",
                "🟠 Tache Bactérienne": "bacterial_spot",
                "🟡 TYLCV": "yellow_leaf_curl_virus",
                "🔵 Moisissure": "leaf_mold",
                "🟤 Alternariose": "early_blight",
                "⚫ Septoriose": "septoria_leaf_spot",
                "🟣 Tache Cible": "target_spot",
                "🔶 Mosaïque": "mosaic_virus",
                "🔺 Acarien": "twospotted_spider_mite",
            }
            
            cols = st.columns(2)
            for i, (label, _) in enumerate(classes_display.items()):
                with cols[i % 2]:
                    st.markdown(f"<small>{label}</small>", unsafe_allow_html=True)
    
    with col_result:
        st.markdown("### 📋 Résultat du Diagnostic")
        
        if uploaded_file and analyze_btn:
            with st.spinner("🔬 Analyse en cours..."):
                import time
                time.sleep(0.5)  # Petit délai pour UX
                
                image = Image.open(uploaded_file)
                
                if model_loaded:
                    prediction = predict(model, image)
                else:
                    prediction = demo_predict(image)
                
                st.success("✅ Analyse terminée !")
            
            render_result(prediction, disease_info)
        
        elif not uploaded_file:
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: #aaa;">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🌿</div>
                <p style="font-size: 1.1rem;">Uploadez une image pour commencer le diagnostic</p>
                <p style="font-size: 0.85rem;">Notre IA analysera votre feuille de tomate et vous proposera un diagnostic précis avec des recommandations de traitement</p>
            </div>
            """, unsafe_allow_html=True)


def page_maladies():
    """Page encyclopédie des maladies"""
    
    disease_info = load_disease_info()
    
    st.markdown("""
    <div class="main-header">
        <div class="main-title">📚 Encyclopédie des Maladies</div>
        <div class="main-subtitle">Guide complet des 10 pathologies détectées par AgriConnect</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Filtre sévérité
    col1, col2 = st.columns([1, 3])
    with col1:
        severity_filter = st.selectbox(
            "Filtrer par sévérité",
            ["Toutes", "Critique", "Élevée", "Moyenne", "Aucune (sain)"]
        )
    
    severity_map = {"Critique": "critical", "Élevée": "high", "Moyenne": "medium", "Aucune (sain)": "none"}
    
    for disease_key, info in disease_info.items():
        # Filtre
        if severity_filter != "Toutes":
            if info.get("severity") != severity_map.get(severity_filter):
                continue
        
        color = info.get("color", "#333")
        severity_labels = {
            "critical": "🔴 CRITIQUE", "high": "🟠 ÉLEVÉE",
            "medium": "🟡 MOYENNE", "none": "🟢 SAIN"
        }
        severity_label = severity_labels.get(info.get("severity", "medium"), "N/A")
        
        with st.expander(f"{info.get('name_fr', disease_key)}  |  {severity_label}  |  {info.get('pathogen', 'N/A')}"):
            col_left, col_right = st.columns(2)
            
            with col_left:
                st.markdown(f"**Description :** {info.get('description', '')}")
                st.markdown(f"**Conditions favorables :** {info.get('conditions', '')}")
                
                symptoms = info.get("symptoms", [])
                if symptoms:
                    st.markdown("**Symptômes :**")
                    for s in symptoms:
                        st.markdown(f"• {s}")
            
            with col_right:
                treatment = info.get("treatment", {})
                
                if treatment.get("bio"):
                    st.markdown("**🌿 Traitement Bio :**")
                    for t in treatment["bio"]:
                        st.markdown(f"• {t}")
                
                if treatment.get("prevention"):
                    st.markdown("**🛡️ Prévention :**")
                    for p in treatment["prevention"][:3]:
                        st.markdown(f"• {p}")


def page_about():
    """Page à propos du projet"""
    
    st.markdown("""
    <div class="main-header">
        <div class="main-title">🌍 À Propos d'AgriConnect</div>
        <div class="main-subtitle">Démocratiser l'accès à l'information agricole en Afrique</div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 Mission")
        st.markdown("""
        AgriConnect est une plateforme multicanale d'assistance agricole intelligente qui 
        **démocratise l'accès à l'information** pour tous les agriculteurs, particulièrement 
        ceux des zones rurales à faible connectivité.
        
        Notre module de **diagnostic par Computer Vision** permet aux agriculteurs de :
        - 📱 Prendre une photo de leur plante malade
        - 🔬 Obtenir un diagnostic précis en quelques secondes
        - 💊 Recevoir des recommandations de traitement personnalisées
        - 📴 Fonctionner **hors-ligne** (TFLite embarqué)
        """)
        
        st.markdown("### 🏗️ Architecture Technique")
        st.markdown("""
        | Composant | Technologie |
        |---|---|
        | Vision AI | EfficientNetB0 + Transfer Learning |
        | Format mobile | TensorFlow Lite (INT8) |
        | Interface | Streamlit |
        | Dataset | PlantVillage 22K images |
        | Classes | 10 (9 maladies + sain) |
        | Précision cible | 85-92% |
        """)
    
    with col2:
        st.markdown("### 📊 Impact Attendu")
        
        metrics = [
            ("280M", "Agriculteurs en Afrique"),
            ("80%", "Sans accès internet stable"),
            ("40%", "Pertes post-récolte évitables"),
            ("+25%", "Gain rendement avec info"),
            ("-35%", "Réduction pertes avec AgriConnect"),
        ]
        
        for value, label in metrics:
            st.markdown(f"""
            <div class="stat-card" style="text-align: left; display: flex; align-items: center; gap: 1rem;">
                <span class="stat-number" style="min-width: 80px;">{value}</span>
                <span class="stat-label" style="font-size: 0.9rem; color: #333;">{label}</span>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("### 🚀 Feuille de Route")
        st.markdown("""
        - ✅ **Phase 1** (Hackathon) : MVP Chatbot SMS + Diagnostic CV + Prix marchés
        - 🔄 **Phase 2** (3 mois) : Pilot 500 agriculteurs région Fès-Meknès  
        - 📈 **Phase 3** (6-12 mois) : Scale 5000 utilisateurs + Marketplace
        - 🌍 **Phase 4** (12-24 mois) : Expansion Algérie, Sénégal
        """)
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: #555;">
        <p style="font-size: 1.2rem; font-style: italic;">
            "Parce que chaque agriculteur mérite un accès égal à l'information"
        </p>
        <strong>AgriConnect — Rab'Hacks 2026 — Défi 4 : Agriculture Intelligente & Connectée</strong><br>
        <a href="mailto:team@agriconnect.africa">team@agriconnect.africa</a>
    </div>
    """, unsafe_allow_html=True)


# ─── PAGE STATISTIQUES ────────────────────────────────────────────────────────

def page_stats():
    """Page statistiques dataset + modèle + batch prediction"""

    disease_info = load_disease_info()
    model, model_loaded = load_model()

    st.markdown("""
    <div class="main-header">
        <div class="main-title">📊 Statistiques & Analyse</div>
        <div class="main-subtitle">Dataset · Performances du modèle · Analyse multi-images</div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📂 Dataset", "🤖 Modèle", "🖼️ Batch Prédiction"])

    # ── Tab 1: Dataset ──────────────────────────────────────────────────────
    with tab1:
        st.markdown("### 📂 Informations sur le Dataset")

        # Compter les images si le dossier existe
        from pathlib import Path as _Path
        data_root = _Path("data_dir")
        counts_train, counts_test = {}, {}
        CLASS_LIST = [
            'bacterial_spot', 'early_blight', 'healthy', 'late_blight',
            'leaf_mold', 'mosaic_virus', 'septoria_leaf_spot',
            'target_spot', 'twospotted_spider_mite', 'yellow_leaf_curl_virus'
        ]
        LABELS_FR = [
            'Tache Bactérienne', 'Alternariose', 'Sain', 'Mildiou',
            'Moisissure', 'Mosaïque', 'Septoriose',
            'Tache Cible', 'Acarien', 'TYLCV'
        ]
        COLORS_CHART = [
            '#e74c3c','#e67e22','#27ae60','#c0392b',
            '#8e44ad','#d35400','#7f8c8d','#16a085','#e74c3c','#f39c12'
        ]

        ds_available = False
        if data_root.exists():
            for cls in CLASS_LIST:
                for split, d in [('train', counts_train), ('test', counts_test)]:
                    p = data_root / split / cls
                    if p.exists():
                        d[cls] = len([f for f in p.iterdir()
                                       if f.suffix.lower() in ['.jpg','.jpeg','.png']])
                    else:
                        d[cls] = 0
            ds_available = True

        if ds_available:
            total_train = sum(counts_train.values())
            total_test  = sum(counts_test.values())

            # KPI cards
            k1, k2, k3, k4 = st.columns(4)
            for col, label, val in [
                (k1, "Images Train", f"{total_train:,}"),
                (k2, "Images Test",  f"{total_test:,}"),
                (k3, "Total",         f"{total_train+total_test:,}"),
                (k4, "Classes",       "10"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class="stat-card">
                        <span class="stat-number">{val}</span>
                        <span class="stat-label">{label}</span>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("#### Distribution des classes")

            # Barres interactives avec plotly
            try:
                import plotly.graph_objects as go
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    name='Train', x=LABELS_FR,
                    y=[counts_train.get(c, 0) for c in CLASS_LIST],
                    marker_color=COLORS_CHART, opacity=0.9,
                    text=[f"{counts_train.get(c,0):,}" for c in CLASS_LIST],
                    textposition='outside'
                ))
                fig.add_trace(go.Bar(
                    name='Test', x=LABELS_FR,
                    y=[counts_test.get(c, 0) for c in CLASS_LIST],
                    marker_color=COLORS_CHART, opacity=0.5,
                ))
                fig.update_layout(
                    barmode='group', height=420,
                    plot_bgcolor='white', paper_bgcolor='white',
                    font=dict(family='DM Sans', size=12),
                    legend=dict(orientation='h', y=1.05),
                    xaxis=dict(tickangle=-30),
                    margin=dict(t=40, b=100, l=40, r=20)
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                # Fallback matplotlib
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(12, 5))
                x = range(len(CLASS_LIST))
                ax.bar([i - 0.2 for i in x], [counts_train.get(c,0) for c in CLASS_LIST],
                       width=0.4, color=COLORS_CHART, label='Train', alpha=0.9)
                ax.bar([i + 0.2 for i in x], [counts_test.get(c,0) for c in CLASS_LIST],
                       width=0.4, color=COLORS_CHART, label='Test', alpha=0.4)
                ax.set_xticks(list(x))
                ax.set_xticklabels(LABELS_FR, rotation=30, ha='right')
                ax.legend()
                ax.grid(axis='y', alpha=0.3)
                st.pyplot(fig)

            # Tableau récapitulatif
            st.markdown("#### Tableau détaillé")
            rows = []
            for cls, lbl in zip(CLASS_LIST, LABELS_FR):
                tr = counts_train.get(cls, 0)
                te = counts_test.get(cls, 0)
                tot = tr + te
                pct = (tr / total_train * 100) if total_train else 0
                rows.append({"Classe": lbl, "Train": tr, "Test": te,
                             "Total": tot, "% Train": f"{pct:.1f}%"})
            import pandas as pd
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("⚠️ Dataset `data_dir/` non trouvé. Placez votre dataset dans ce dossier.")

    # ── Tab 2: Modèle ────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### 🤖 Performances du Modèle")

        metrics_path = _Path("model/training_metrics.json")
        eval_path    = _Path("model/evaluation/evaluation_report.json")

        if metrics_path.exists():
            with open(metrics_path) as f:
                m = json.load(f)

            c1, c2, c3, c4 = st.columns(4)
            for col, label, val, suffix in [
                (c1, "Accuracy Test",    m.get('test_accuracy', 0),      "%"),
                (c2, "Top-3 Accuracy",   m.get('test_top3_accuracy', 0), "%"),
                (c3, "Loss",             m.get('test_loss', 0),          ""),
                (c4, "Date Entraînement",m.get('training_date', 'N/A'),  ""),
            ]:
                with col:
                    display = f"{val*100:.1f}{suffix}" if suffix == "%" else \
                              (f"{val:.4f}" if isinstance(val, float) else val)
                    st.markdown(f"""
                    <div class="stat-card">
                        <span class="stat-number">{display}</span>
                        <span class="stat-label">{label}</span>
                    </div>
                    """, unsafe_allow_html=True)

            # Courbe d'entraînement
            import glob
            curves = glob.glob("model/training_history_*.png")
            if curves:
                st.markdown("#### Courbes d'Apprentissage")
                st.image(sorted(curves)[-1], use_container_width=True)
        else:
            st.info("ℹ️ Modèle non encore entraîné. Lancez d'abord l'entraînement:")
            st.code("python model/train.py --data_dir data_dir --epochs 30",
                    language="bash")

        if eval_path.exists():
            with open(eval_path) as f:
                ev = json.load(f)
            st.markdown("#### Rapport d'Évaluation par Classe")
            rows_ev = []
            for cls, lbl in zip(CLASS_LIST, LABELS_FR):
                p = ev.get('per_class', {}).get(cls, {})
                rows_ev.append({
                    "Classe": lbl,
                    "Precision": f"{p.get('precision',0):.3f}",
                    "Recall":    f"{p.get('recall',0):.3f}",
                    "F1-Score":  f"{p.get('f1_score',0):.3f}",
                    "AUC":       f"{p.get('auc',0):.3f}",
                })
            import pandas as pd
            st.dataframe(pd.DataFrame(rows_ev), use_container_width=True, hide_index=True)

            # Matrices de confusion
            cm_imgs = [
                ("model/evaluation/confusion_matrix_norm.png", "Matrice de Confusion (normalisée)"),
                ("model/evaluation/roc_curves.png",            "Courbes ROC"),
                ("model/evaluation/per_class_accuracy.png",    "Accuracy par Classe"),
            ]
            for img_path, caption in cm_imgs:
                if _Path(img_path).exists():
                    st.markdown(f"#### {caption}")
                    st.image(img_path, use_container_width=True)
        else:
            if metrics_path.exists():
                st.info("Lancez l'évaluation complète pour voir les détails par classe:")
                st.code("python model/evaluate.py --data_dir data_dir", language="bash")

        st.markdown("#### 🏗️ Architecture EfficientNetB0")
        st.code("""
Input (256×256×3)
  └─▶ Data Augmentation (flip, rotation±10°, zoom±10%)
      └─▶ EfficientNetB0 (ImageNet weights, 4M params)
          └─▶ GlobalAveragePooling2D
              └─▶ BatchNormalization
                  └─▶ Dense(512, relu) + Dropout(0.30)
                      └─▶ Dense(256, relu) + Dropout(0.20)
                          └─▶ Dense(10, softmax)  →  10 classes

# Phase 1 (30 epochs): base gelée, LR=1e-3
# Phase 2 (15 epochs): fine-tuning top-30, LR=1e-4
# Export: .h5 (Keras)  +  .tflite (mobile INT8 ~5MB)
""", language="text")

    # ── Tab 3: Batch Prédiction ──────────────────────────────────────────────
    with tab3:
        st.markdown("### 🖼️ Analyse Multi-Images (Batch)")
        st.markdown("Uploadez plusieurs photos simultanément pour un rapport groupé.")

        if not model_loaded:
            st.info("ℹ️ Mode démonstration — les prédictions sont simulées.")

        uploaded_files = st.file_uploader(
            "Choisir plusieurs images",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            label_visibility="collapsed"
        )

        if uploaded_files:
            st.markdown(f"**{len(uploaded_files)} image(s) chargée(s)**")

            if st.button("🔍 Analyser toutes les images", type="primary"):
                results = []
                progress = st.progress(0, text="Analyse en cours...")

                for i, uf in enumerate(uploaded_files):
                    img = Image.open(uf)
                    pred = predict(model, img) if model_loaded else demo_predict(img)
                    results.append({"file": uf.name, "image": img, "pred": pred})
                    progress.progress((i + 1) / len(uploaded_files),
                                      text=f"Analysé {i+1}/{len(uploaded_files)}")

                progress.empty()
                st.success(f"✅ {len(results)} images analysées !")

                # Résumé tableau
                st.markdown("#### 📋 Résumé des Résultats")
                import pandas as pd
                df_rows = []
                for r in results:
                    p = r["pred"]
                    info = disease_info.get(p["predicted_class"], {})
                    df_rows.append({
                        "Fichier": r["file"],
                        "Diagnostic": info.get("name_fr", p["predicted_class"]),
                        "Confiance": f"{p['confidence']*100:.1f}%",
                        "Urgence": info.get("urgency", "N/A").upper(),
                    })
                df = pd.DataFrame(df_rows)

                # Colorer l'urgence
                def color_urgency(val):
                    colors = {
                        "CRITICAL": "background-color: #fde8e8; color: #c0392b",
                        "URGENT":   "background-color: #fef9e7; color: #d35400",
                        "MODERATE": "background-color: #eafaf1; color: #1e8449",
                        "NONE":     "background-color: #eafaf1; color: #1e8449",
                    }
                    return colors.get(val, "")

                st.dataframe(
                    df.style.applymap(color_urgency, subset=["Urgence"]),
                    use_container_width=True, hide_index=True
                )

                # Résumé graphique
                disease_counts = df["Diagnostic"].value_counts()
                if len(disease_counts) > 1:
                    st.markdown("#### 📊 Répartition des Diagnostics")
                    try:
                        import plotly.express as px
                        fig_pie = px.pie(
                            values=disease_counts.values,
                            names=disease_counts.index,
                            color_discrete_sequence=COLORS_CHART,
                            hole=0.4
                        )
                        fig_pie.update_layout(height=350, margin=dict(t=20,b=20))
                        st.plotly_chart(fig_pie, use_container_width=True)
                    except ImportError:
                        import matplotlib.pyplot as plt
                        fig2, ax2 = plt.subplots(figsize=(6, 4))
                        ax2.pie(disease_counts.values, labels=disease_counts.index,
                                autopct='%1.1f%%', colors=COLORS_CHART)
                        st.pyplot(fig2)

                # Galerie détaillée
                st.markdown("#### 🖼️ Détail par Image")
                cols_per_row = 3
                for row_start in range(0, len(results), cols_per_row):
                    row_items = results[row_start:row_start + cols_per_row]
                    cols = st.columns(cols_per_row)
                    for col, r in zip(cols, row_items):
                        with col:
                            p = r["pred"]
                            info = disease_info.get(p["predicted_class"], {})
                            color = info.get("color", "#27ae60")
                            st.image(r["image"], caption=r["file"],
                                     use_container_width=True)
                            st.markdown(f"""
                            <div style="border-left: 4px solid {color};
                                        padding: 6px 10px; border-radius: 4px;
                                        background: white; font-size: 0.85rem;">
                                <strong style="color:{color}">
                                    {info.get('name_fr', p['predicted_class'])}
                                </strong><br>
                                Confiance: <b>{p['confidence']*100:.1f}%</b>
                            </div>
                            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="upload-hint">
                📂 Sélectionnez plusieurs images de feuilles de tomate<br>
                <small>Le rapport groupé sera généré automatiquement</small>
            </div>
            """, unsafe_allow_html=True)


# ─── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    render_sidebar()

    pages = {
        "🔬 Diagnostic":     page_diagnostic,
        "📚 Maladies":       page_maladies,
        "📊 Statistiques":   page_stats,
        "🌍 À Propos":       page_about,
    }

    if "page" not in st.session_state:
        st.session_state.page = "🔬 Diagnostic"

    # Barre de navigation
    st.markdown("""
    <style>
    div[data-testid="stHorizontalBlock"] > div > div > button {
        border-radius: 8px !important;
        transition: all 0.2s ease;
    }
    </style>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 2])
    nav_map = [
        (col1, "🔬 Diagnostic"),
        (col2, "📚 Maladies"),
        (col3, "📊 Statistiques"),
        (col4, "🌍 À Propos"),
    ]
    for col, page_name in nav_map:
        with col:
            if st.button(page_name, use_container_width=True,
                         type="primary" if st.session_state.page == page_name else "secondary"):
                st.session_state.page = page_name
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    pages[st.session_state.page]()


if __name__ == "__main__":
    main()
