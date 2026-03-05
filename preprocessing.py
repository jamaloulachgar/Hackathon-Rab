import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import img_to_array, load_img

# Paramètres
IMG_SIZE = (224, 224)
DATASETS = ['train', 'test']
CLASSES = [
    'bacterial_spot', 'early_blight', 'healthy', 'late_blight', 'leaf_mold',
    'mosaic_virus', 'septoria_leaf_spot', 'target_spot', 'twospotted_spider_mite', 'yellow_leaf_curl_virus'
]

# Fonction pour charger et prétraiter les images
def load_and_preprocess_images(dataset_dir):
    images = []
    labels = []
    for class_name in CLASSES:
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            try:
                img = load_img(img_path, target_size=IMG_SIZE)
                img_array = img_to_array(img) / 255.0  # Normalisation
                images.append(img_array)
                labels.append(class_name)
            except Exception as e:
                print(f"Erreur lors du chargement de {img_path}: {e}")
    return np.array(images), np.array(labels)

# Prétraitement et sauvegarde
for dataset in DATASETS:
    print(f"Prétraitement du dataset: {dataset}")
    images, labels = load_and_preprocess_images(dataset)
    np.save(f"{dataset}_images.npy", images)
    pd.DataFrame({'label': labels}).to_csv(f"{dataset}_labels.csv", index=False)
    print(f"{dataset}: {images.shape[0]} images sauvegardées.")

print("Prétraitement terminé.")
