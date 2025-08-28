# imports
import heapq
import math
from collections import Counter
import numpy as np
from skimage import io, color

# Φόρτωση εικόνων
arr1 = io.imread("images-project-2/airplane.jpg")
arr2 = io.imread("images-project-2/bridge.jpg")

# Μετατροπή σε 8-bit αποχρώσεις (0-255)
arr1 = (arr1 * 255).astype(np.uint8) if arr1.max() <= 1 else arr1.astype(np.uint8)
arr2 = (arr2 * 255).astype(np.uint8) if arr2.max() <= 1 else arr2.astype(np.uint8)


# Υπολογισμός εντροπίας (βαθμός της αταξίας)
def calculate_entropy(probabilities):
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


# Huffman Node
class Node:
    def __init__(self, symbol=None, freq=0):
        self.symbol = symbol
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq


# Αναδρομική Huffman κωδικοποίηση
def build_huffman_tree(frequencies):
    # Μετατροπή κάθε συμβόλου σε κόμβο και εισαγωγή τους σε min-heap
    heap = [Node(symbol, freq) for symbol, freq in frequencies.items()]
    heapq.heapify(heap)

    # Επανάληψη μέχρι να μείνει ένας κόμβος: συγχώνευση των δύο κόμβων με τη μικρότερη συχνότητα
    while len(heap) > 1:
        node1 = heapq.heappop(heap)
        node2 = heapq.heappop(heap)
        merged = Node(freq=node1.freq + node2.freq)
        merged.left = node1
        merged.right = node2
        heapq.heappush(heap, merged)

    # Επιστροφή της ρίζας του δέντρου Huffman
    return heap[0] if heap else None


# Αναδρομική κατασκευή του λεξικού κωδικοποίησης από το δέντρο Huffman
def huffman_codes(node, prefix="", code_map=None):
    if code_map is None:
        code_map = {}
    if node is None:
        return code_map
    if node.symbol is not None:
        code_map[node.symbol] = prefix # Αν φτάσαμε σε φύλλο, αποθηκεύουμε τον κωδικό για το σύμβολο
    else:
        # Αναδρομική κατασκευή για το αριστερό και δεξί υποδέντρο
        huffman_codes(node.left, prefix + "0", code_map)
        huffman_codes(node.right, prefix + "1", code_map)
    return code_map


# Εφαρμογή της μεθόδου κωδικοποίησης Huffman
def huffman_compression(image_array):
    # Επίπεδη αναπαράσταση της εικόνας και καταμέτρηση των συμβόλων
    flat = image_array.flatten()
    counts = Counter(flat)
    total = len(flat)

    # Υπολογισμός πιθανοτήτων και εντροπίας
    probabilities = [count / total for count in counts.values()]
    entropy = calculate_entropy(probabilities)

    # Κατασκευή δέντρου Huffman και λεξικού κωδικοποίησης
    root = build_huffman_tree(counts)
    codes = huffman_codes(root)

    # Υπολογισμός μέσου μήκους κωδικού
    avg_code_length = sum((counts[sym] / total) * len(code) for sym, code in codes.items())

    # Υπολογισμός συμπίεσης: αρχικά bits / bits μετά τη συμπίεση
    original_bits = total * 8
    compressed_bits = sum(counts[sym] * len(codes[sym]) for sym in counts)
    compression_ratio = original_bits / compressed_bits

    return codes, avg_code_length, entropy, compression_ratio


# Αποτελέσματα
def print_results(img_name, coding, avg_length, entropy, compression_ratio):
    print(f"\nHuffman: Αποτελέσματα για την εικόνα: {img_name}")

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


# Εφαρμογή της μεθόδου συμπίεσης-κωδικοποίησης Huffman και εκτύπωση
huff_airplane, len_huff_airplane, ent_huff_airplane, cr_huff_airplane = huffman_compression(arr1)
huff_bridge, len_huff_bridge, ent_huff_bridge, cr_huff_bridge = huffman_compression(arr2)

print_results("airplane.jpg", huff_airplane, len_huff_airplane, ent_huff_airplane, cr_huff_airplane)
print_results("bridge.jpg", huff_bridge, len_huff_bridge, ent_huff_bridge, cr_huff_bridge)

print("\nΑριθμός μοναδικών τιμών φωτεινότητας:")
print("airplane.jpg:", len(np.unique(arr1)))
print("bridge.jpg:", len(np.unique(arr2)))
