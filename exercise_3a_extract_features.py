# imports
import os
import numpy as np
import cv2
from skimage import io, color, feature
from skimage.feature import graycomatrix, graycoprops
from skimage.transform import resize
from tqdm import tqdm

# Ορισμός των dataset directories
datasets = {
    'chcek': 'chcek',
    'test': 'test'
}

# Εξαγωγή χαρακτηριστικών
def extract_features_from_image(image_path):
    # Ανάγνωση και μετατροπή εικόνας σε grayscale
    image = io.imread(image_path)
    gray = color.rgb2gray(image)
    gray = (gray * 255).astype(np.uint8)
    gray = cv2.resize(gray, (128, 128))

    # GLCM - πίνακας συνεμφάνισης για υφές
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    glcm_flat = glcm[:, :, 0, 0].flatten() # μετατροπή σε 1D πίνακα

    # LBP histogram
    radius = 1
    n_points = 8 * radius
    lbp = feature.local_binary_pattern(gray, n_points, radius, method='uniform')
    hist, bin_edges = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
    lbp_hist = hist / hist.sum()

    # HoG - καταγραφή γραμμικών χαρακτηριστικών
    resized = resize(gray, (128, 64))
    hog_feat = feature.hog(resized, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=False, feature_vector=False)
    hog_flat = hog_feat.flatten()

    # Συνένωση όλων των χαρακτηριστικών σε ένα διάνυσμα
    return np.concatenate([glcm_flat, lbp_hist, hog_flat])


# Επεξεργασία κάθε dataset (chcek, test)
for dataset_name, dataset_path in datasets.items():
    features = []
    labels = []

    print(f"Processing dataset: {dataset_name}")
    for class_name in os.listdir(dataset_path):
        class_folder = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_folder):
            continue # Παράλειψη αν δεν είναι φάκελος
        print(f"\tClass: {class_name}")
        # Για κάθε εικόνα στον φάκελο της κλάσης
        for filename in tqdm(os.listdir(class_folder)):
            if filename.lower().endswith(('.jpg', '.jpeg')): # Έλεγχος εγκυρότητας εικόνας
                img_path = os.path.join(class_folder, filename)
                try:
                    # Εξαγωγή διανύσματος χαρακτηριστικών από την εικόνα
                    feat_vector = extract_features_from_image(img_path)
                    features.append(feat_vector) # Προσθήκη στο σύνολο χαρακτηριστικών
                    labels.append(class_name) # Προσθήκη της αντίστοιχης ετικέτας
                except Exception as e:
                    print(f"\tFailed to process {filename}: {e}")

    # Αποθήκευση χαρακτηριστικών και ετικετών σε αρχεία .npy
    np.save(f"{dataset_name}_features.npy", np.array(features))
    np.save(f"{dataset_name}_labels.npy", np.array(labels))
    print(f"Saved features and labels to {dataset_name}_features.npy and {dataset_name}_labels.npy\n")

