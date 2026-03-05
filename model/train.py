"""
AgriConnect - Script d'Entraînement du Modèle (VERSION CORRIGÉE)
Transfer Learning avec EfficientNetB0 pour classification maladies tomate

CORRECTIONS v2:
- Utilise preprocess_input EfficientNet (PAS rescale=1/255)
- Suppression des couches d'augmentation dans le modèle
- IMG_SIZE = 224 (natif EfficientNetB0, ~20% plus rapide CPU)

Usage:
    python model/train.py --data_dir data_dir --epochs 20
"""

import os
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)


# ─── CONFIG ────────────────────────────────────────────────────────────────────

# EfficientNetB0 natif = 224×224 (plus rapide que 256 sur CPU)
IMG_SIZE   = 224
BATCH_SIZE = 32
NUM_CLASSES = 10
CLASS_NAMES = [
    'bacterial_spot', 'early_blight', 'healthy', 'late_blight',
    'leaf_mold', 'mosaic_virus', 'septoria_leaf_spot',
    'target_spot', 'twospotted_spider_mite', 'yellow_leaf_curl_virus'
]


# ─── MODÈLE ────────────────────────────────────────────────────────────────────

def build_model(num_classes: int = NUM_CLASSES, fine_tune: bool = False):
    """
    Construit un modèle EfficientNetB0 avec transfer learning

    CORRECTION v2:
    - PAS de couches d'augmentation dans le modèle
    - Le preprocessing est géré par preprocess_input dans le générateur
    - training=False → BatchNorm en mode inférence (stable)
    """
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    base_model.trainable = fine_tune

    if fine_tune:
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        n_trainable = sum(1 for l in base_model.layers if l.trainable)
        print(f"Fine-tuning: {n_trainable} couches dégelées")

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # PAS d'augmentation ici — training=False pour stabiliser BatchNorm
    x = base_model(inputs, training=False)

    # Tête de classification
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs, name='AgriConnect_TomatoDisease')


# ─── DATA PIPELINE ─────────────────────────────────────────────────────────────

def create_data_generators(data_dir: str, batch_size: int = BATCH_SIZE):
    """
    CORRECTION v2:
    - preprocessing_function=preprocess_input  (PAS rescale=1/255 !)
    - EfficientNet fait son propre scaling interne [-1, 1]
    - L'augmentation est UNIQUEMENT dans le générateur train
    """
    # Train: augmentation + preprocessing EfficientNet
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.15,
        brightness_range=[0.8, 1.2],
        shear_range=0.1,
        fill_mode='nearest',
        validation_split=0.15
    )

    # Test/Val: JUSTE le preprocessing, pas d'augmentation
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode='categorical',
        classes=CLASS_NAMES,
        subset='training',
        shuffle=True,
        seed=42
    )

    val_gen = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode='categorical',
        classes=CLASS_NAMES,
        subset='validation',
        shuffle=False,
        seed=42
    )

    test_gen = test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )

    print(f"\n✅ Données chargées:")
    print(f"   Train: {train_gen.samples} images")
    print(f"   Validation: {val_gen.samples} images")
    print(f"   Test: {test_gen.samples} images")
    print(f"   Classes: {list(train_gen.class_indices.keys())}")

    return train_gen, val_gen, test_gen


# ─── ENTRAÎNEMENT ──────────────────────────────────────────────────────────────

def train(data_dir: str, epochs: int = 20, fine_tune_epochs: int = 10):
    """
    Pipeline complet 2 phases avec preprocessing corrigé
    """
    os.makedirs("model", exist_ok=True)
    os.makedirs("model/logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    train_gen, val_gen, test_gen = create_data_generators(data_dir)

    # ── PHASE 1: Transfer Learning ──────────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 1: Transfer Learning (base gelée)")
    print("="*60)

    model = build_model(fine_tune=False)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                 keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc')]
    )
    model.summary()

    callbacks1 = [
        ModelCheckpoint(
            "model/tomato_disease_model.keras",
            monitor='val_accuracy', save_best_only=True, verbose=1
        ),
        # Aussi en .h5 pour compatibilité
        ModelCheckpoint(
            "model/tomato_disease_model.h5",
            monitor='val_accuracy', save_best_only=True, verbose=0
        ),
        EarlyStopping(
            monitor='val_accuracy', patience=6,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3,
            min_lr=1e-6, verbose=1
        ),
        TensorBoard(log_dir=f"model/logs/{timestamp}_phase1", histogram_freq=0)
    ]

    history1 = model.fit(
        train_gen, epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks1, verbose=1
    )

    # ── PHASE 2: Fine-tuning ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 2: Fine-tuning couches supérieures EfficientNetB0")
    print("="*60)

    model_ft = build_model(fine_tune=True)
    model_ft.load_weights("model/tomato_disease_model.keras")

    model_ft.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                 keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc')]
    )

    callbacks2 = [
        ModelCheckpoint(
            "model/tomato_disease_model.keras",
            monitor='val_accuracy', save_best_only=True, verbose=1
        ),
        ModelCheckpoint(
            "model/tomato_disease_model.h5",
            monitor='val_accuracy', save_best_only=True, verbose=0
        ),
        EarlyStopping(
            monitor='val_accuracy', patience=8,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.3, patience=4,
            min_lr=1e-7, verbose=1
        ),
    ]

    history2 = model_ft.fit(
        train_gen, epochs=fine_tune_epochs,
        validation_data=val_gen,
        callbacks=callbacks2, verbose=1
    )

    # ── Évaluation finale ────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("ÉVALUATION FINALE SUR TEST SET")
    print("="*60)

    best_model = keras.models.load_model("model/tomato_disease_model.keras")
    test_loss, test_acc, test_top3 = best_model.evaluate(test_gen, verbose=1)

    print(f"\n✅ Résultats:")
    print(f"   Accuracy : {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"   Top-3 Acc: {test_top3:.4f} ({test_top3*100:.1f}%)")
    print(f"   Loss     : {test_loss:.4f}")

    metrics = {
        "test_accuracy": float(test_acc),
        "test_top3_accuracy": float(test_top3),
        "test_loss": float(test_loss),
        "training_date": timestamp,
        "img_size": IMG_SIZE,
        "classes": CLASS_NAMES
    }
    with open("model/training_metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    print("✅ Métriques sauvegardées: model/training_metrics.json")

    export_tflite(best_model)
    plot_training_history(history1, history2, timestamp)

    return best_model, metrics


# ─── EXPORT TFLITE ─────────────────────────────────────────────────────────────

def export_tflite(model):
    """Exporte le modèle en TFLite (INT8) pour déploiement mobile"""
    print("\n📱 Export TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open("model/tomato_disease_model.tflite", 'wb') as f:
        f.write(tflite_model)
    size_mb = len(tflite_model) / 1024 / 1024
    print(f"✅ TFLite exporté: {size_mb:.1f} MB → model/tomato_disease_model.tflite")


# ─── COURBES ───────────────────────────────────────────────────────────────────

def plot_training_history(history1, history2, timestamp):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    all_acc     = history1.history['accuracy']     + history2.history['accuracy']
    all_val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    all_loss    = history1.history['loss']          + history2.history['loss']
    all_val_loss= history1.history['val_loss']     + history2.history['val_loss']
    split = len(history1.history['accuracy'])

    axes[0].plot(all_acc,     label='Train', color='#27ae60', lw=2)
    axes[0].plot(all_val_acc, label='Val',   color='#e74c3c', lw=2)
    axes[0].axvline(x=split, color='gray', linestyle='--', alpha=0.7, label='Fine-tuning')
    axes[0].set_title('Accuracy'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(all_loss,     label='Train', color='#27ae60', lw=2)
    axes[1].plot(all_val_loss, label='Val',   color='#e74c3c', lw=2)
    axes[1].axvline(x=split, color='gray', linestyle='--', alpha=0.7, label='Fine-tuning')
    axes[1].set_title('Loss'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.suptitle('AgriConnect - Courbes Entraînement', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fname = f"model/training_history_{timestamp}.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Courbes sauvegardées: {fname}")


# ─── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='AgriConnect - Entraînement')
    parser.add_argument('--data_dir',         type=str, default='data_dir')
    parser.add_argument('--epochs',           type=int, default=20)
    parser.add_argument('--fine_tune_epochs', type=int, default=10)
    parser.add_argument('--batch_size',       type=int, default=32)
    args = parser.parse_args()

    print("🌱 AgriConnect - Entraînement EfficientNetB0 (v2 - preprocessing corrigé)")
    print(f"   Dataset    : {args.data_dir}")
    print(f"   Image size : {IMG_SIZE}×{IMG_SIZE}")
    print(f"   Epochs P1  : {args.epochs}")
    print(f"   Epochs P2  : {args.fine_tune_epochs}")
    print(f"   GPU dispo  : {len(tf.config.list_physical_devices('GPU'))} GPU(s)")

    BATCH_SIZE = args.batch_size

    model, metrics = train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs
    )

    print(f"\n🎉 Terminé! Accuracy finale: {metrics['test_accuracy']*100:.1f}%")
