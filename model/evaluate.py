"""
AgriConnect - Script d'Évaluation du Modèle
Génère matrice de confusion, rapport de classification, courbes ROC

Usage:
    python model/evaluate.py --data_dir data_dir --model model/tomato_disease_model.h5
"""

import os
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize

# ─── CONFIG ────────────────────────────────────────────────────────────────────

CLASS_NAMES = [
    'bacterial_spot', 'early_blight', 'healthy', 'late_blight',
    'leaf_mold', 'mosaic_virus', 'septoria_leaf_spot',
    'target_spot', 'twospotted_spider_mite', 'yellow_leaf_curl_virus'
]

CLASS_LABELS_FR = {
    'bacterial_spot': 'Tache Bactérienne',
    'early_blight': 'Alternariose',
    'healthy': 'Sain',
    'late_blight': 'Mildiou',
    'leaf_mold': 'Moisissure',
    'mosaic_virus': 'Mosaïque',
    'septoria_leaf_spot': 'Septoriose',
    'target_spot': 'Tache Cible',
    'twospotted_spider_mite': 'Acarien',
    'yellow_leaf_curl_virus': 'TYLCV'
}

IMG_SIZE = 224
BATCH_SIZE = 32


# ─── CHARGEMENT ────────────────────────────────────────────────────────────────

def load_model_safe(model_path: str):
    """Charge le modèle avec gestion d'erreur"""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Modèle non trouvé: {model_path}")
    print(f"✅ Chargement du modèle: {model_path}")
    model = tf.keras.models.load_model(model_path)
    print(f"   Paramètres: {model.count_params():,}")
    return model


def get_test_generator(data_dir: str):
    """Crée le générateur de données test sans augmentation"""
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_gen = test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False  # important pour matrice de confusion
    )
    print(f"✅ Test set: {test_gen.samples} images, {len(CLASS_NAMES)} classes")
    return test_gen


def get_predictions(model, test_gen):
    """Obtient les prédictions sur tout le test set"""
    print("\n🔬 Calcul des prédictions...")
    y_pred_proba = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = test_gen.classes
    print(f"✅ {len(y_pred)} prédictions calculées")
    return y_true, y_pred, y_pred_proba


# ─── VISUALISATIONS ────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, save_dir: str, normalize: bool = True):
    """Génère et sauvegarde la matrice de confusion"""
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_display = cm_normalized
        fmt = '.2f'
        title_suffix = '(normalisée %)'
    else:
        cm_display = cm
        fmt = 'd'
        title_suffix = '(valeurs absolues)'

    fig, ax = plt.subplots(figsize=(14, 12))

    labels_fr = [CLASS_LABELS_FR[c] for c in CLASS_NAMES]

    im = ax.imshow(cm_display, interpolation='nearest',
                   cmap=plt.cm.RdYlGn if normalize else plt.cm.Blues)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(labels_fr, rotation=45, ha='right', fontsize=11)
    ax.set_yticklabels(labels_fr, fontsize=11)
    ax.set_xlabel('Classe Prédite', fontsize=13, fontweight='bold', labelpad=15)
    ax.set_ylabel('Classe Réelle', fontsize=13, fontweight='bold', labelpad=15)
    ax.set_title(f'AgriConnect — Matrice de Confusion {title_suffix}',
                 fontsize=14, fontweight='bold', pad=20)

    # Valeurs dans les cellules
    thresh = cm_display.max() / 2.0
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            val = cm_display[i, j]
            txt = f'{val:{fmt}}' if not normalize else f'{val:.0%}'
            color = 'white' if val < thresh else 'black'
            ax.text(j, i, txt, ha='center', va='center',
                    fontsize=9, color=color, fontweight='bold')

    plt.tight_layout()
    fname = f"{save_dir}/confusion_matrix{'_norm' if normalize else ''}.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"✅ Matrice de confusion sauvegardée: {fname}")
    plt.close()
    return cm


def plot_roc_curves(y_true, y_pred_proba, save_dir: str):
    """Courbes ROC multiclasse (One-vs-Rest)"""
    y_true_bin = label_binarize(y_true, classes=range(len(CLASS_NAMES)))

    fig, ax = plt.subplots(figsize=(12, 9))

    colors = plt.cm.tab10(np.linspace(0, 1, len(CLASS_NAMES)))
    auc_scores = {}

    for i, (cls, color) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores[cls] = roc_auc
        label_fr = CLASS_LABELS_FR[cls]
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f'{label_fr} (AUC={roc_auc:.3f})')

    # Ligne aléatoire
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.6, label='Aléatoire (AUC=0.5)')
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color='gray')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Taux de Faux Positifs (FPR)', fontsize=12)
    ax.set_ylabel('Taux de Vrais Positifs (TPR)', fontsize=12)
    ax.set_title('AgriConnect — Courbes ROC par Classe (One-vs-Rest)',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    mean_auc = np.mean(list(auc_scores.values()))
    ax.text(0.55, 0.05, f'AUC Moyen: {mean_auc:.3f}',
            transform=ax.transAxes, fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    fname = f"{save_dir}/roc_curves.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"✅ Courbes ROC sauvegardées: {fname}")
    plt.close()
    return auc_scores


def plot_per_class_accuracy(y_true, y_pred, save_dir: str):
    """Accuracy par classe sous forme de barres"""
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    labels_fr = [CLASS_LABELS_FR[c] for c in CLASS_NAMES]
    colors = ['#27ae60' if a >= 0.90 else '#f39c12' if a >= 0.80 else '#e74c3c'
              for a in per_class_acc]

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(CLASS_NAMES)), per_class_acc * 100,
                  color=colors, edgecolor='white', linewidth=1.5)

    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{acc:.1%}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.axhline(y=90, color='green', linestyle='--', alpha=0.5, linewidth=1.5,
               label='Objectif 90%')
    ax.axhline(y=np.mean(per_class_acc) * 100, color='blue', linestyle='-.',
               alpha=0.6, linewidth=1.5, label=f'Moy: {np.mean(per_class_acc):.1%}')

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(labels_fr, rotation=30, ha='right', fontsize=10)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_ylim([0, 108])
    ax.set_title('AgriConnect — Accuracy par Classe', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Légende couleurs
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor='#27ae60', label='≥ 90% (Excellent)'),
        Patch(facecolor='#f39c12', label='80-90% (Bon)'),
        Patch(facecolor='#e74c3c', label='< 80% (À améliorer)')
    ]
    ax.legend(handles=legend_elems + [plt.Line2D([0], [0], color='green',
              linestyle='--', label='Objectif 90%')],
              loc='upper right', fontsize=9)

    plt.tight_layout()
    fname = f"{save_dir}/per_class_accuracy.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"✅ Accuracy par classe sauvegardée: {fname}")
    plt.close()


def plot_wrong_predictions(model, test_gen, y_true, y_pred, save_dir: str, n_examples: int = 12):
    """Affiche des exemples de mauvaises prédictions"""
    wrong_idx = np.where(y_true != y_pred)[0]
    if len(wrong_idx) == 0:
        print("🎉 Aucune erreur de classification!")
        return

    n_show = min(n_examples, len(wrong_idx))
    selected = np.random.choice(wrong_idx, n_show, replace=False)

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    fig.suptitle('AgriConnect — Exemples d\'Erreurs de Classification',
                 fontsize=14, fontweight='bold')
    axes = axes.flatten()

    # Récupérer les images
    all_files = test_gen.filepaths

    for plot_idx, img_idx in enumerate(selected):
        if plot_idx >= len(axes):
            break
        ax = axes[plot_idx]

        try:
            img = plt.imread(all_files[img_idx])
            ax.imshow(img)
        except Exception:
            ax.set_facecolor('#eee')

        true_label = CLASS_LABELS_FR[CLASS_NAMES[y_true[img_idx]]]
        pred_label = CLASS_LABELS_FR[CLASS_NAMES[y_pred[img_idx]]]

        ax.set_title(f'Réel: {true_label}\nPrédit: {pred_label}',
                     fontsize=9, color='#e74c3c', fontweight='bold')
        ax.axis('off')

    # Cacher axes non utilisés
    for i in range(n_show, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    fname = f"{save_dir}/wrong_predictions.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"✅ Erreurs de classification sauvegardées: {fname}")
    plt.close()


# ─── RAPPORT ───────────────────────────────────────────────────────────────────

def save_evaluation_report(y_true, y_pred, auc_scores: dict, save_dir: str):
    """Sauvegarde le rapport complet en JSON"""
    labels_fr = [CLASS_LABELS_FR[c] for c in CLASS_NAMES]

    report = classification_report(
        y_true, y_pred,
        target_names=labels_fr,
        output_dict=True,
        zero_division=0
    )

    full_report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "overall": {
            "accuracy": report['accuracy'],
            "macro_f1": report['macro avg']['f1-score'],
            "weighted_f1": report['weighted avg']['f1-score'],
        },
        "per_class": {
            cls: {
                "precision": report[CLASS_LABELS_FR[cls]]['precision'],
                "recall": report[CLASS_LABELS_FR[cls]]['recall'],
                "f1_score": report[CLASS_LABELS_FR[cls]]['f1-score'],
                "auc": auc_scores.get(cls, 0),
                "support": report[CLASS_LABELS_FR[cls]]['support'],
            }
            for cls in CLASS_NAMES
        }
    }

    fname = f"{save_dir}/evaluation_report.json"
    with open(fname, 'w', encoding='utf-8') as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"✅ Rapport JSON sauvegardé: {fname}")

    # Affichage console
    print("\n" + "="*65)
    print("   AgriConnect — RAPPORT D'ÉVALUATION")
    print("="*65)
    print(f"\n📊 Résultats globaux:")
    print(f"   Accuracy globale : {report['accuracy']:.4f} ({report['accuracy']*100:.2f}%)")
    print(f"   Macro F1-Score   : {report['macro avg']['f1-score']:.4f}")
    print(f"   Weighted F1      : {report['weighted avg']['f1-score']:.4f}")

    print(f"\n{'Classe':<30} {'Prec':>6} {'Recall':>8} {'F1':>6} {'AUC':>7}")
    print("-"*60)
    for cls in CLASS_NAMES:
        lbl = CLASS_LABELS_FR[cls]
        p = full_report['per_class'][cls]
        print(f"  {lbl:<28} {p['precision']:.3f}   {p['recall']:.3f}   "
              f"{p['f1_score']:.3f}   {p['auc']:.3f}")
    print()

    return full_report


# ─── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='AgriConnect - Évaluation du Modèle')
    parser.add_argument('--data_dir', type=str, default='data_dir',
                        help='Chemin vers le dataset (défaut: data_dir)')
    parser.add_argument('--model', type=str, default='model/tomato_disease_model.h5',
                        help='Chemin vers le modèle (défaut: model/tomato_disease_model.h5)')
    parser.add_argument('--save_dir', type=str, default='model/evaluation',
                        help='Dossier de sortie des rapports (défaut: model/evaluation)')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    print("🌱 AgriConnect — Évaluation du Modèle")
    print(f"   Modèle: {args.model}")
    print(f"   Dataset: {args.data_dir}")
    print(f"   Sortie: {args.save_dir}")

    # Chargement
    model = load_model_safe(args.model)
    test_gen = get_test_generator(args.data_dir)

    # Prédictions
    y_true, y_pred, y_pred_proba = get_predictions(model, test_gen)

    # Visualisations
    print("\n📊 Génération des visualisations...")
    plot_confusion_matrix(y_true, y_pred, args.save_dir, normalize=True)
    plot_confusion_matrix(y_true, y_pred, args.save_dir, normalize=False)
    auc_scores = plot_roc_curves(y_true, y_pred_proba, args.save_dir)
    plot_per_class_accuracy(y_true, y_pred, args.save_dir)
    plot_wrong_predictions(model, test_gen, y_true, y_pred, args.save_dir)

    # Rapport
    save_evaluation_report(y_true, y_pred, auc_scores, args.save_dir)

    print(f"\n🎉 Évaluation terminée! Résultats dans: {args.save_dir}/")


if __name__ == "__main__":
    main()
