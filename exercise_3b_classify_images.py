# imports
import cv2
import numpy as np
from skimage import io, color, feature
from skimage.feature import graycomatrix
from skimage.transform import resize
import os
from tqdm import tqdm

# Ορισμός φακέλων δεδομένων
datasets = {
    'chcek': 'chcek',
    'test': 'test'
}

# Εξαγωγή κάθε χαρακτηριστικού ξεχωριστά
def flatten_features(image_path):
    # Ανάγνωση και μετατροπή εικόνας σε grayscale
    image = io.imread(image_path)
    gray = color.rgb2gray(image)
    gray = (gray * 255).astype(np.uint8)
    gray = cv2.resize(gray, (128, 128)) # Σταθερό μέγεθος για συνέπεια

    # GLCM - μετατροπή πίνακα συνεμφάνισης σε μονοδιάστατο διάνυσμα
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    glcm_flattened = glcm[:, :, 0, 0].flatten(order='C')

    # LBP - επιπέδωση
    radius = 1
    n_points = 8 * radius
    lbp = feature.local_binary_pattern(gray, n_points, radius, method='uniform')
    lbp_flattened = lbp.flatten(order='C')

    # HoG - εξαγωγή και επιπέδωση του HoG feature map
    resized = resize(gray, (128, 64))  # αναλογία (height, width) για HoG
    hog = feature.hog(resized, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                      visualize=False, feature_vector=False)
    hog_flattened = hog.flatten(order='C')

    return glcm_flattened, lbp_flattened, hog_flattened


# Επεξεργασία κάθε dataset
for dataset_name, dataset_path in datasets.items():
    # Λίστες για αποθήκευση όλων των χαρακτηριστικών
    glcm_all, lbp_all, hog_all, labels, filenames = [], [], [], [], []

    print(f"Processing dataset: {dataset_name}")
    for class_name in os.listdir(dataset_path):
        class_folder = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_folder):
            continue # Παράβλεψη αν δεν είναι φάκελος
        print(f"\tClass: {class_name}")
        for filename in tqdm(os.listdir(class_folder)):
            if filename.lower().endswith(('.jpg', '.jpeg')): # Έλεγχος εγκυρότητας εικόνας
                img_path = os.path.join(class_folder, filename)
                try:
                    # Αναπαράσταση των χαρακτηριστικών GLCM, LBP, HOG
                    glcm_vec, lbp_vec, hog_vec = flatten_features(img_path)
                    glcm_all.append(glcm_vec)
                    lbp_all.append(lbp_vec)
                    hog_all.append(hog_vec)
                    labels.append(class_name.lower()) # ετικέτα
                    filenames.append(filename)
                except Exception as e:
                    print(f"\tFailed to process {filename}: {e}")

    # Αποθήκευση των αποτελεσμάτων ανά χαρακτηριστικό
    np.save(f"{dataset_name}_glcm_flat.npy", np.array(glcm_all, dtype=object))
    np.save(f"{dataset_name}_lbp_flat.npy", np.array(lbp_all, dtype=object))
    np.save(f"{dataset_name}_hog_flat.npy", np.array(hog_all, dtype=object))
    np.save(f"{dataset_name}_labels.npy", np.array(labels))
    np.save(f"{dataset_name}_filenames.npy", np.array(filenames))

    print(f"Saved flattened features for {dataset_name}\n")

