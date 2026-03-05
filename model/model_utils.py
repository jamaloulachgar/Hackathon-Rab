"""
AgriConnect - Model Utilities
Gestion du modèle de Computer Vision pour diagnostic maladies tomate
"""

import os
import json
import numpy as np
from pathlib import Path
from PIL import Image

# Classes dans l'ordre du dataset
CLASS_NAMES = [
    'bacterial_spot',
    'early_blight',
    'healthy',
    'late_blight',
    'leaf_mold',
    'mosaic_virus',
    'septoria_leaf_spot',
    'target_spot',
    'twospotted_spider_mite',
    'yellow_leaf_curl_virus'
]

IMG_SIZE = 256
MODEL_PATH = "model/tomato_disease_model.h5"


def load_disease_info():
    """Charge les informations sur les maladies depuis le JSON"""
    for candidate in [Path("disease_info.json"), Path("data/disease_info.json")]:
        if candidate.exists():
            with open(candidate, 'r', encoding='utf-8') as f:
                return json.load(f)
    raise FileNotFoundError("disease_info.json introuvable (cherché à la racine et dans data/)")


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Prétraite une image PIL pour l'inférence
    
    Args:
        image: Image PIL
    Returns:
        Array numpy normalisé (1, 256, 256, 3)
    """
    # Redimensionner
    image = image.resize((IMG_SIZE, IMG_SIZE))
    
    # Convertir en RGB si nécessaire
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convertir en array et normaliser
    img_array = np.array(image, dtype=np.float32)
    img_array = img_array / 255.0
    
    # Ajouter dimension batch
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def load_model():
    """
    Charge le modèle TensorFlow/Keras
    Returns le modèle ou None si pas encore entraîné
    """
    try:
        import tensorflow as tf
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
            return model
        else:
            return None
    except ImportError:
        return None


def predict_disease(model, image: Image.Image) -> dict:
    """
    Prédit la maladie d'une feuille de tomate
    
    Args:
        model: Modèle TF chargé
        image: Image PIL de la feuille
    
    Returns:
        dict avec predicted_class, confidence, top3_predictions
    """
    # Prétraitement
    img_array = preprocess_image(image)
    
    # Prédiction
    predictions = model.predict(img_array, verbose=0)[0]
    
    # Classe prédite
    predicted_idx = np.argmax(predictions)
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence = float(predictions[predicted_idx])
    
    # Top 3 prédictions
    top3_idx = np.argsort(predictions)[::-1][:3]
    top3 = [
        {
            "class": CLASS_NAMES[i],
            "confidence": float(predictions[i])
        }
        for i in top3_idx
    ]
    
    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "top3_predictions": top3,
        "all_predictions": {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))}
    }


def get_confidence_level(confidence: float) -> tuple:
    """Retourne niveau de confiance et couleur associée"""
    if confidence >= 0.85:
        return "Très élevée", "#27ae60", "✅"
    elif confidence >= 0.70:
        return "Élevée", "#2ecc71", "✅"
    elif confidence >= 0.55:
        return "Modérée", "#f39c12", "⚠️"
    else:
        return "Faible - Consultez un agronome", "#e74c3c", "❌"
