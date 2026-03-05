# AgriConnect 🌿 — Diagnostic Maladies Tomate par IA

**Projet Rab'Hacks 2026** — Intelligence Artificielle pour l'Agriculture Africaine

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red.svg)](https://streamlit.io/)

---

## 🎯 Objectif

AgriConnect est une application de **diagnostic automatique des maladies de feuilles de tomate** basée sur la vision par ordinateur (Computer Vision). Elle utilise un modèle EfficientNetB0 fine-tuné sur ~22 000 images pour détecter 10 classes (9 maladies + plant sain), avec une précision visée de >90%.

---

## 🗂️ Structure du Projet

```
HACKATHON RAB/
├── app.py                        # 🖥️  Interface Streamlit principale
├── disease_info.json             # 📋 Infos maladies (FR + AR, traitements)
├── requirements.txt              # 📦 Dépendances Python
├── run_app.bat                   # 🚀 Script de lancement Windows
├── preprocessing.py              # 🔧 Prétraitement basique
│
├── data_dir/                     # 🗃️  Dataset principal
│   ├── train/                    # ~18 000 images (augmentées)
│   │   ├── bacterial_spot/
│   │   ├── early_blight/
│   │   ├── healthy/
│   │   ├── late_blight/
│   │   ├── leaf_mold/
│   │   ├── mosaic_virus/
│   │   ├── septoria_leaf_spot/
│   │   ├── target_spot/
│   │   ├── twospotted_spider_mite/
│   │   └── yellow_leaf_curl_virus/
│   └── test/                     # ~4 000 images
│       └── [mêmes classes]
│
├── data/
│   └── explore.py                # 📊 Analyse exploratoire (EDA)
│
└── model/
    ├── train.py                  # 🏋️  Script d'entraînement EfficientNetB0
    ├── model_utils.py            # 🔧 Utilitaires de prédiction
    ├── evaluate.py               # 📈 Évaluation (matrice confusion, ROC)
    ├── tomato_disease_model.h5   # 🤖 Modèle entraîné (après training)
    ├── tomato_disease_model.tflite # 📱 Version mobile TFLite
    └── training_metrics.json     # 📊 Métriques d'entraînement
```

---

## 🚀 Guide Démarrage Rapide

### 1. Installation des Dépendances

```bash
# Activer l'environnement virtuel (si pas encore fait)
.venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

### 2. Lancer l'Application (Mode Démo)

```bash
# Double-cliquer sur run_app.bat  OU en terminal:
streamlit run app.py
# → Ouvre http://localhost:8501
```

> ℹ️ **Mode Démonstration** : Sans modèle entraîné, l'app simule des prédictions pour tester l'interface.

---

## 🏋️ Entraînement du Modèle IA

### Étape 1 : Analyser le Dataset (optionnel)

```bash
python data/explore.py --data_dir data_dir
```

Génère :
- `data/eda_distribution.png` — Distribution des classes
- `data/eda_samples.png` — Exemples d'images par classe
- `data/eda_pie.png` — Répartition camembert
- `data/dataset_stats.json` — Statistiques JSON

### Étape 2 : Entraîner le Modèle

```bash
# Entraînement complet (recommandé, nécessite GPU ou ~3h CPU)
python model/train.py --data_dir data_dir --epochs 30 --fine_tune_epochs 15

# Entraînement rapide pour tester (1 epoch)
python model/train.py --data_dir data_dir --epochs 1 --fine_tune_epochs 1

# Avec batch size réduit si mémoire insuffisante
python model/train.py --data_dir data_dir --epochs 30 --batch_size 16
```

**Résultats après entraînement :**
- `model/tomato_disease_model.h5` — Modèle Keras sauvegardé
- `model/tomato_disease_model.tflite` — Version mobile compressée
- `model/training_metrics.json` — Accuracy, Loss, Top-3 Accuracy
- `model/training_history_*.png` — Courbes d'apprentissage

### Étape 3 : Évaluer le Modèle

```bash
python model/evaluate.py --data_dir data_dir --model model/tomato_disease_model.h5
```

Génère dans `model/evaluation/` :
- `confusion_matrix_norm.png` — Matrice de confusion normalisée
- `confusion_matrix.png` — Valeurs absolues
- `roc_curves.png` — Courbes ROC (AUC par classe)
- `per_class_accuracy.png` — Accuracy par classe
- `wrong_predictions.png` — Exemples d'erreurs
- `evaluation_report.json` — Rapport complet (precision, recall, F1, AUC)

### Étape 4 : Lancer l'App avec le Modèle Réel

```bash
streamlit run app.py
# → L'app détecte automatiquement model/tomato_disease_model.h5
```

---

## 🤖 Architecture du Modèle

```
Input (256×256×3)
    └─▶ Data Augmentation (flip, rotation, zoom)
        └─▶ EfficientNetB0 (poids ImageNet pré-entraînés)
            └─▶ GlobalAveragePooling2D
                └─▶ BatchNormalization
                    └─▶ Dense(512, relu) + Dropout(0.3)
                        └─▶ Dense(256, relu) + Dropout(0.2)
                            └─▶ Dense(10, softmax) → 10 classes
```

### Stratégie d'Entraînement (Transfer Learning 2 phases)

| Phase | Couches actives | LR | Epochs | But |
|-------|----------------|------|--------|-----|
| Phase 1 | Tête seulement (base gelée) | 1e-3 | 30 | Apprendre les features spécifiques tomates |
| Phase 2 | Top 30 couches EfficientNet | 1e-4 | 15 | Fine-tuning pour améliorer précision |

---

## 🌿 Classes Détectées

| Classe | Nom FR | Pathogène | Urgence |
|--------|--------|-----------|---------|
| `bacterial_spot` | Tache Bactérienne | *Xanthomonas campestris* | ⚠️ Urgent |
| `early_blight` | Alternariose | *Alternaria solani* | ℹ️ Modéré |
| `healthy` | Plant Sain | — | ✅ Aucune |
| `late_blight` | Mildiou | *Phytophthora infestans* | 🚨 Critique |
| `leaf_mold` | Moisissure des Feuilles | *Passalora fulva* | ℹ️ Modéré |
| `mosaic_virus` | Virus de la Mosaïque | TMV/ToMV | ⚠️ Urgent |
| `septoria_leaf_spot` | Septoriose | *Septoria lycopersici* | ℹ️ Modéré |
| `target_spot` | Tache Cible | *Corynespora cassiicola* | ℹ️ Modéré |
| `twospotted_spider_mite` | Acarien Tétranyque | *Tetranychus urticae* | ⚠️ Urgent |
| `yellow_leaf_curl_virus` | TYLCV (Jaunisse) | TYLCV | 🚨 Critique |

---

## 📱 Déploiement Mobile (TFLite)

Le script d'entraînement génère automatiquement `model/tomato_disease_model.tflite` (quantisé INT8, ~5MB), compatible avec :
- Android (TensorFlow Lite)
- iOS (via CoreML converter)
- Raspberry Pi (mode offline)

---

## 🔧 Dépannage

| Problème | Solution |
|----------|----------|
| `disease_info.json introuvable` | Vérifier que le fichier est à la racine du projet |
| `CUDA out of memory` | Réduire `--batch_size 16` |
| `ModuleNotFoundError` | Réinstaller `pip install -r requirements.txt` |
| App en mode démo | Entraîner d'abord le modèle (Étape 2) |
| TF non disponible | `pip install tensorflow>=2.15.0` |

---

## 👥 Équipe

Projet développé dans le cadre du **Rab'Hacks 2026** — Hackathon Agriculture Intelligente Afrique.

> *"Démocratiser l'accès à l'information agricole pour chaque agriculteur africain"*
