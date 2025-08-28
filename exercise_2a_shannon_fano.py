# imports
import numpy as np
from collections import Counter
import math
from skimage import io

# Φόρτωση εικόνων
arr1 = io.imread("images-project-2/airplane.jpg")
arr2 = io.imread("images-project-2/bridge.jpg")

# Μετατροπή σε 8-bit αποχρώσεις (0-255)
arr1 = (arr1 * 255).astype(np.uint8)
arr2 = (arr2 * 255).astype(np.uint8)


# Υπολογισμός εντροπίας (βαθμός της αταξίας)
def calculate_entropy(probabilities):
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


# Αναδρομική Shannon-Fano κωδικοποίηση
def shannon_fano(symbols_probs):
    if len(symbols_probs) == 1:
        return {symbols_probs[0][0]: ''}
    total = sum(prob for symbol, prob in symbols_probs)
    acc = 0
    split_idx = 0
    for i, (_, prob) in enumerate(symbols_probs):
        acc += prob
        if acc >= total / 2:
            split_idx = i + 1
            break
    left = shannon_fano(symbols_probs[:split_idx])
    right = shannon_fano(symbols_probs[split_idx:])
    for k in left:
        left[k] = '0' + left[k]
    for k in right:
        right[k] = '1' + right[k]
    return {**left, **right}


# Συνάρτηση συμπίεσης Shannon-Fano
def full_shannon_fano_analysis(image_array):
    # Μετατροπή του πίνακα εικόνας σε μονοδιάστατο πίνακα (flatten)
    flat = image_array.flatten()

    # Καταμέτρηση της συχνότητας εμφάνισης κάθε τιμής φωτεινότητας (pixel)
    counts = Counter(flat)
    total_pixels = len(flat)

    # Ταξινόμηση των τιμών κατά φθίνουσα συχνότητα
    sorted_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)

    # Υπολογισμός πιθανοτήτων εμφάνισης για κάθε σύμβολο
    probabilities = [count / total_pixels for _, count in sorted_counts]

    # Συνδυασμός συμβόλων με τις αντίστοιχες πιθανότητες
    symbols_probs = list(zip([s for s, _ in sorted_counts], probabilities))

    entropy = calculate_entropy(probabilities) # εντροπία
    codebook = shannon_fano(sorted_counts) # λεξικό κωδικοποίησης

    # Υπολογισμός μέσου μήκους κωδικού
    avg_code_length = sum(prob * len(codebook[sym]) for sym, prob in symbols_probs)

    # Υπολογισμός του συνολικού πλήθους bit της συμπιεσμένης εικόνας
    compressed_bits = sum(counts[sym] * len(codebook[sym]) for sym in counts)

    # Υπολογισμός πραγματικού λόγου συμπίεσης (αρχικά bits / συμπιεσμένα bits)
    compression_ratio_real = (total_pixels * 8) / compressed_bits

    # Υπολογισμός θεωρητικού λόγου συμπίεσης
    compression_ratio_ideal = 8 / avg_code_length

    return {
        "codebook": codebook,
        "entropy": entropy,
        "avg_code_length": avg_code_length,
        "compression_ratio_real": compression_ratio_real,
        "compression_ratio_ideal": compression_ratio_ideal
    }


# Αποτελέσματα
def print_results(img_name, coding, avg_length, entropy, compression_ratio):
    print(f"\nShannon_Fano: Αποτελέσματα για την εικόνα: {img_name}")

    # 1. Κωδικές λέξεις (πρώτες 20)
    print("\n1) Αντιστοιχία τιμών φωτεινότητας με κωδικές λέξεις:")
    for i, (gray_value, code) in enumerate(coding.items()):
        print(f"  Τιμή φωτεινότητας {gray_value:3d} -> {code}")
        if i >= 19:
            print("  ... (περιορισμός στις πρώτες 20)")
            break

    # 2. Μέσο μήκος κωδικής λέξης
    print(f"\n2) Μέσο μήκος κωδικής λέξης: {avg_length:.4f} bits")

    # 3. Εντροπία
    print(f"3) Εντροπία εικόνας: {entropy:.4f} bits")

    # 4. Λόγος συμπίεσης
    print(f"4) Λόγος συμπίεσης: {compression_ratio:.4f} (αρχικά bits / συμπιεσμένα bits)")


results_airplane = full_shannon_fano_analysis(arr1)
results_bridge = full_shannon_fano_analysis(arr2)

# Εκτύπωση αποτελεσμάτων για airplane.jpg
print_results(
    "airplane.jpg",
    results_airplane["codebook"],
    results_airplane["avg_code_length"],
    results_airplane["entropy"],
    results_airplane["compression_ratio_real"]
)

# Εκτύπωση αποτελεσμάτων για bridge.jpg
print_results(
    "bridge.jpg",
    results_bridge["codebook"],
    results_bridge["avg_code_length"],
    results_bridge["entropy"],
    results_bridge["compression_ratio_real"]
)

print("\nΑριθμός μοναδικών τιμών φωτεινότητας:")
print("airplane.jpg:", len(np.unique(arr1)))
print("bridge.jpg:", len(np.unique(arr2)))
