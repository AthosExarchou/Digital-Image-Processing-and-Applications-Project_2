# imports
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from collections import defaultdict

# Φόρτωση δεδομένων
glcm_data = np.load("chcek_glcm_flat.npy", allow_pickle=True)
lbp_data = np.load("chcek_lbp_flat.npy", allow_pickle=True)
hog_data = np.load("chcek_hog_flat.npy", allow_pickle=True)
train_labels = np.load("chcek_labels.npy", allow_pickle=True)
train_filenames = np.load("chcek_filenames.npy", allow_pickle=True)

glcm_test_data = np.load("test_glcm_flat.npy", allow_pickle=True)
lbp_test_data = np.load("test_lbp_flat.npy", allow_pickle=True)
hog_test_data = np.load("test_hog_flat.npy", allow_pickle=True)
test_labels = np.load("test_labels.npy", allow_pickle=True)
test_filenames = np.load("test_filenames.npy", allow_pickle=True)

classes = sorted(set(label.lower() for label in train_labels))

# Κανονικοποίηση
scaler_glcm = StandardScaler()
scaler_lbp = StandardScaler()
scaler_hog = StandardScaler()

glcm_data = scaler_glcm.fit_transform(glcm_data.tolist())
glcm_test_data = scaler_glcm.transform(glcm_test_data.tolist())

lbp_data = scaler_lbp.fit_transform(lbp_data.tolist())
lbp_test_data = scaler_lbp.transform(lbp_test_data.tolist())

hog_data = scaler_hog.fit_transform(hog_data.tolist())
hog_test_data = scaler_hog.transform(hog_test_data.tolist())

# Εκπαίδευση ταξινομητών
rf_glcm = RandomForestClassifier(n_estimators=550, random_state=42)
rf_glcm.fit(glcm_data, train_labels)

rf_lbp = RandomForestClassifier(n_estimators=9890, random_state=42)
rf_lbp.fit(lbp_data, train_labels)

mlp_hog = MLPClassifier(hidden_layer_sizes=(30,), max_iter=500, random_state=42)
mlp_hog.fit(hog_data, train_labels)

# Πρόβλεψη (Random Forest & MLP)
y_true = [label.lower() for label in test_labels]
y_pred_glcm_rf = [label.lower() for label in rf_glcm.predict(glcm_test_data)]
y_pred_lbp_rf = [label.lower() for label in rf_lbp.predict(lbp_test_data)]
y_pred_hog_mlp = [label.lower() for label in mlp_hog.predict(hog_test_data)]

# Υπολογισμός πρωτοτύπων ανά κλάση (Γ.)
def compute_class_prototypes(features, labels):
    class_feats = defaultdict(list)
    for feat, label in zip(features, labels):
        class_feats[label.lower()].append(feat)
    return {cls: np.mean(vectors, axis=0) for cls, vectors in class_feats.items()}

prototypes_glcm = compute_class_prototypes(glcm_data, train_labels)
prototypes_lbp = compute_class_prototypes(lbp_data, train_labels)
prototypes_hog = compute_class_prototypes(hog_data, train_labels)

# Ταξινόμηση βάσει μικρότερης απόστασης από prototype (Δ.)
def classify_sample(sample, prototypes):
    distances = {cls: np.linalg.norm(sample - proto) for cls, proto in prototypes.items()}
    pred_class = min(distances, key=distances.get)
    return pred_class, distances

# Πρόβλεψη βάσει prototypes
y_pred_glcm_proto, y_pred_lbp_proto, y_pred_hog_proto = [], [], []
for i in range(len(test_labels)):
    pred_g, dist_g = classify_sample(glcm_test_data[i], prototypes_glcm)
    pred_l, dist_l = classify_sample(lbp_test_data[i], prototypes_lbp)
    pred_h, dist_h = classify_sample(hog_test_data[i], prototypes_hog)

    y_pred_glcm_proto.append(pred_g)
    y_pred_lbp_proto.append(pred_l)
    y_pred_hog_proto.append(pred_h)

# Αποτελέσματα ταξινομητών (Random Forest / MLP)
print("\nΑποτελέσματα (Ε. - RF στα GLCM & LBP, MLP στο HoG)\n")
print("GLCM (RF) Accuracy:", accuracy_score(y_true, y_pred_glcm_rf))
print("LBP (RF) Accuracy:", accuracy_score(y_true, y_pred_lbp_rf))
print("HoG (MLP) Accuracy:", accuracy_score(y_true, y_pred_hog_mlp))

# Αποτελέσματα ταξινόμησης βάσει πρωτοτύπων
print("\nΑποτελέσματα (Ε. - Prototype-Based Classification)\n")
print("GLCM Prototype Accuracy:", accuracy_score(y_true, y_pred_glcm_proto))
print("LBP Prototype Accuracy:", accuracy_score(y_true, y_pred_lbp_proto))
print("HoG Prototype Accuracy:", accuracy_score(y_true, y_pred_hog_proto))

# Αποτελέσματα για 1 εικόνα ανά κλάση
shown_classes = set()
print("\nΑποτελέσματα (ΣΤ. - Αποστάσεις σε πρωτότυπα)")

for i in range(len(test_labels)):
    true_class = test_labels[i].lower()
    if true_class in shown_classes:
        continue

    print(f"\nΕικόνα: {test_filenames[i]} (Class: {true_class})")

    pred_class_glcm, dist_glcm = classify_sample(glcm_test_data[i], prototypes_glcm)
    print("GLCM distances:")
    for cls in classes:
        print(f"  To {cls}: {dist_glcm[cls]:.4f}")

    pred_class_lbp, dist_lbp = classify_sample(lbp_test_data[i], prototypes_lbp)
    print("LBP distances:")
    for cls in classes:
        print(f"  To {cls}: {dist_lbp[cls]:.4f}")

    pred_class_hog, dist_hog = classify_sample(hog_test_data[i], prototypes_hog)
    print("HoG distances:")
    for cls in classes:
        print(f"  To {cls}: {dist_hog[cls]:.4f}")

    shown_classes.add(true_class)
    if len(shown_classes) == 4:
        break

