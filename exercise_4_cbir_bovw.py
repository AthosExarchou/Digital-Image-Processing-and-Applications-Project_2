# imports
import cv2
import os
import numpy as np
from scipy.spatial.distance import euclidean
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

dataset_path_bishop = "images-resized/bishop_resized"
dataset_path_knight = "images-resized/knight-resize"
dataset_path_pawn = "images-resized/pawn_resized"
dataset_path_queen = "images-resized/Queen-Resized"
dataset_path_rook = "images-resized/Rook-resize"

# Α. Ερώτημα

def load_images_and_convert(dataset_path):
    images = []
    dataset_path = os.path.expanduser(dataset_path)
    for filename in os.listdir(dataset_path):
        if filename.endswith('.jpg'):
            img_path = os.path.join(dataset_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                images.append(img)

    return images


# Φόρτωση όλων των εικόνων ανά κατηγορία
bishop_images = load_images_and_convert(dataset_path_bishop)
knight_images = load_images_and_convert(dataset_path_knight)
pawn_images = load_images_and_convert(dataset_path_pawn)
queen_images = load_images_and_convert(dataset_path_queen)
rook_images = load_images_and_convert(dataset_path_rook)

# Συνένωση όλων των εικόνων σε μία λίστα
all_images = bishop_images + knight_images + pawn_images + queen_images + rook_images

# Αποθήκευση descriptors
all_descriptors = []
all_keypoints = []
all_scales = []
all_orientations = []
all_sigmas = []
count_img = 0

print("Εξαγωγή χαρακτηριστικών...")
# Εξαγωγή των SIFT χαρακτηριστικών
sift = cv2.SIFT_create()
for idx, image in enumerate(all_images):
    count_img += 1
    try:
        # Εξαγωγή keypoints και descriptors από κάθε εικόνα
        keypoints, descriptors = sift.detectAndCompute(image, None)

        scales = [kp.size for kp in keypoints]
        orientations = [kp.angle for kp in keypoints]
        sigmas = [kp.response for kp in keypoints]

        if descriptors is not None and len(descriptors) > 0:
            all_descriptors.append(descriptors)
            all_keypoints.append(keypoints)
            all_scales.append(scales)
            all_orientations.append(orientations)
            all_sigmas.append(sigmas)
    except Exception as e:
        continue

# Εμφάνιση αποτελεσμάτων
print("Α. Ολοκληρώθηκε η εξαγωγή χαρακτηριστικών.")
print("Number of descriptors:", len(all_descriptors))
print("Number of images:", count_img)

# Συνένωση όλων των descriptors σε ένα array για clustering
all_descriptors_concat = np.vstack(all_descriptors)

# Εφαρμογή KMeans για clustering των descriptors (Visual Words)
num_clusters = 500
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init='auto')
kmeans.fit(all_descriptors_concat)


# Για κάθε εικόνα, δημιουργία histogram των visual words
def compute_bovw_histogram(descriptors, kmeans, num_clusters):
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(num_clusters)
    words = kmeans.predict(descriptors)
    histogram, bin_edges = np.histogram(words, bins=np.arange(num_clusters + 1))
    # Κανονικοποιούμε το histogram
    histogram = histogram.astype("float32")
    histogram /= (histogram.sum() + 1e-7) # Κανονικοποίηση
    return histogram


# BoVW χαρακτηριστικά για όλες τις εικόνες του dataset
bovw_features = []
for desc in all_descriptors:
    hist = compute_bovw_histogram(desc, kmeans, num_clusters)
    bovw_features.append(hist)

# Β. Ερώτημα
query_paths = [
    "Queen-Resized/00000000_resized.jpg",
    "Queen-Resized/00000001_resized.jpg",
    "Rook-resize/00000001_resized.jpg",
    "Rook-resize/00000002_resized.jpg",
    "bishop_resized/00000000_resized.jpg",
    "bishop_resized/00000002_resized.jpg",
    "knight-resize/00000001_resized.jpg",
    "knight-resize/00000002_resized.jpg",
    "pawn_resized/00000001_resized.jpg",
    "pawn_resized/00000002_resized.jpg"
]

search_descriptors = []
for query_path in query_paths:
    img = cv2.imread(
        os.path.expanduser(f"images-resized/{query_path}"),
        cv2.IMREAD_GRAYSCALE)
    if img is not None:
        sift = cv2.SIFT_create()
        keypoints, descriptors = sift.detectAndCompute(img, None)

        if descriptors is not None and len(descriptors) > 0:
            search_descriptors.append(descriptors)
        else:
            print(f"Δεν βρέθηκαν χαρακτηριστικά για την εικόνα: {query_path}")

print(f"\nΒ. Συνολικά, βρέθηκαν χαρακτηριστικά από {len(search_descriptors)} εικόνες αναζήτησης.")


# Υπολογισμός μέσων αποστάσεων SIFT descriptors μεταξύ queries και dataset
def compute_similarity(search_descriptors, all_descriptors):
    distances = []

    for search_desc in search_descriptors:
        distances_for_search = []
        for desc in all_descriptors:
            # Υπολογισμός όλων των αποστάσεων ανάμεσα στους descriptors
            dists = cdist(search_desc, desc, metric='euclidean') # Ζεύγη αποστάσεων
            # Παίρνω το μέσο όρο, ή τη μέση ελάχιστη απόσταση
            avg_dist = np.mean(dists)
            distances_for_search.append(avg_dist)

        distances.append(distances_for_search)

    return distances


# Υπολογισμός της απόστασης για όλες τις εικόνες αναζήτησης με βάση το dataset
distances = compute_similarity(search_descriptors, all_descriptors)

# Υπολογισμός BoVW histogram για τις εικόνες αναζήτησης
query_bovw_features = []
for desc in search_descriptors:
    hist = compute_bovw_histogram(desc, kmeans, num_clusters)
    query_bovw_features.append(hist)


# Υπολογισμός αποστάσεων μεταξύ query και dataset εικόνων βάσει BoVW
def compute_bovw_similarity(query_features, dataset_features):
    distances = []
    for q_feat in query_features:
        dists = [euclidean(q_feat, feat) for feat in dataset_features]
        distances.append(dists)
    return distances


# Υπολογισμός
bovw_distances = compute_bovw_similarity(query_bovw_features, bovw_features)

# Γ. Ερώτημα

# Τα labels των dataset images - same order όπως στο all_images
dataset_labels = (
        ['bishop'] * len(bishop_images) +
        ['knight'] * len(knight_images) +
        ['pawn'] * len(pawn_images) +
        ['queen'] * len(queen_images) +
        ['rook'] * len(rook_images)
)

# Labels για κάθε query image (βάση path)
query_labels = []
label_map = {
    "bishop": "bishop",
    "knight": "knight",
    "pawn": "pawn",
    "Queen": "queen",
    "Rook": "rook"
}

for query_path in query_paths:
    for keyword in label_map:
        if keyword in query_path:
            query_labels.append(label_map[keyword])
            break


# Υπολογισμός top-10 accuracy για κάθε query
accuracies = []

for i, dists in enumerate(bovw_distances):
    query_label = query_labels[i]

    # Ταξινόμηση των αποστάσεων και επιλογή top-10 indices
    sorted_indices = np.argsort(dists)

    # Top-10 indices
    top_10_indices = sorted_indices[:10]

    # Εκτύπωση των top-10 εικόνων και των αποστάσεών τους
    print(f"Query {i + 1} ({query_label}) -> Top-10 images and distances:")
    for idx in top_10_indices:
        print(f"Image: {dataset_labels[idx]}, Distance: {dists[idx]:.4f}")

    # Εύρεση πόσα από αυτά έχουν το ίδιο label με το query
    correct_matches = sum(1 for idx in top_10_indices if dataset_labels[idx] == query_label)

    # Υπολογισμός accuracy για το συγκεκριμένο query
    accuracy = correct_matches / 10.0
    accuracies.append(accuracy)

    print(f"Accuracy for Query {i + 1}: {accuracy * 100:.2f}%\n")

# Τελική μέση ακρίβεια ανάκτησης
mean_accuracy = np.mean(accuracies)
print(f"\nΜέση ακρίβεια ανάκτησης: {mean_accuracy * 100:.2f}%")

# Δ. Ερώτημα
print("\nΔ. Ερώτημα:")
# top-10 αποτελέσματα ανάκτησης για τις πρώτες 3 εικόνες αναζήτησης
example_queries = [0, 1, 2]  # Εικόνες αναζήτησης: Queen-Resized/00000000_resized.jpg, Queen-Resized/00000001_resized.jpg, Rook-resize/00000001_resized.jpg

# Εμφάνιση των top-10 αποτελεσμάτων για κάθε εικόνα αναζήτησης
for query_idx in example_queries:
    query_label = query_labels[query_idx]
    dists = bovw_distances[query_idx] # Αποστάσεις για την αντίστοιχη εικόνα αναζήτησης

    # Ταξινόμηση των αποστάσεων και επιλογή top-10 indices
    sorted_indices = np.argsort(dists)

    # Top-10 indices
    top_10_indices = sorted_indices[:10]

    # Εκτύπωση των top-10 εικόνων και των αποστάσεών τους
    print(f"Query {query_idx + 1} ({query_label}) -> Top-10 images and distances:")
    for idx in top_10_indices:
        print(f"Image: {dataset_labels[idx]}, Distance: {dists[idx]:.4f}")

    # Εύρεση πόσα από αυτά έχουν το ίδιο label με το query
    correct_matches = sum(1 for idx in top_10_indices if dataset_labels[idx] == query_label)

    # Υπολογισμός accuracy για το συγκεκριμένο query
    accuracy = correct_matches / 10.0
    print(f"Accuracy for Query {query_idx + 1}: {accuracy * 100:.2f}%\n")

# Τελική μέση ακρίβεια ανάκτησης για τις πρώτες 3 εικόνες αναζήτησης
mean_accuracy_example = np.mean(
    [sum(1 for idx in np.argsort(bovw_distances[i])[:10] if dataset_labels[idx] == query_labels[i]) / 10.0 for i in
     example_queries])
print(f"Μέση ακρίβεια ανάκτησης για τις πρώτες 3 εικόνες αναζήτησης: {mean_accuracy_example * 100:.2f}%")

# Εμφάνιση αποτελεσμάτων για το τελευταίο query που εμφανίστηκε
for i, idx in enumerate(top_10_indices):
    plt.subplot(2, 5, i+1)
    plt.imshow(all_images[idx], cmap='gray')
    plt.title(dataset_labels[idx])
    plt.axis('off')
plt.suptitle(f"Top-10 results for Query {query_idx + 1} ({query_label})")
plt.show()

