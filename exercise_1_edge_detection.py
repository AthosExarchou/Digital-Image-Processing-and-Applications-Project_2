# imports
import matplotlib.pyplot as plt
from skimage import io, color, filters, feature
import numpy as np

# Φόρτωση grayscale εικόνων
leaf = io.imread("images-project-2/leaf.jpg")
xray = io.imread("images-project-2/X-ray.jpeg")
parking_lot = io.imread("images-project-2/parking-lot.jpg")

# Ανίχνευση ακμών με Canny
def canny_edge_detection(image, sigma=2.0, T1=10, T2=20):
    return feature.canny(image, sigma=sigma, low_threshold=T1, high_threshold=T2)

# Sobel με προσαρμοσμένο threshold
def sobel_edge_detection(image, threshold):
    # applies Gaussian blur first
    smoothed = filters.gaussian(image, sigma=1.0)
    grad_h = filters.sobel_h(smoothed)
    grad_v = filters.sobel_v(smoothed)
    magnitude = np.hypot(grad_h, grad_v)
    magnitude = (magnitude / np.max(magnitude)) * 255
    return magnitude > threshold

# Prewitt με προσαρμοσμένο threshold
def prewitt_edge_detection(image, threshold):
    # applies Gaussian blur first
    smoothed = filters.gaussian(image, sigma=1.0)
    grad_h = filters.prewitt_h(smoothed)
    grad_v = filters.prewitt_v(smoothed)
    magnitude = np.hypot(grad_h, grad_v)
    magnitude = (magnitude / np.max(magnitude)) * 255
    return magnitude > threshold

# Λίστα εικόνων
images = [leaf, xray, parking_lot]
# Προσαρμοσμένα κατώφλια ανά εικόνα
sobel_thresholds = [50, 15, 75]
prewitt_thresholds = [50, 15, 75]

# Δημιουργία διαγραμμάτων
fig, axs = plt.subplots(3, 4, figsize=(12, 12))

for i, image in enumerate(images):
    axs[i, 0].imshow(image, cmap="gray")
    axs[i, 0].set_title("Αρχική εικόνα")
    axs[i, 0].axis("off")

    # Φίλτρο Canny με σ=2, Τ1=10, Τ2=20
    canny_edges = canny_edge_detection(image)
    axs[i, 1].imshow(canny_edges, cmap="gray")
    axs[i, 1].set_title("Φίλτρο Canny")
    axs[i, 1].axis("off")

    # Φίλτρο Sobel με threshold ανά εικόνα
    sobel_edges = sobel_edge_detection(image, sobel_thresholds[i])
    axs[i, 2].imshow(sobel_edges, cmap="gray")
    axs[i, 2].set_title("Φίλτρο Sobel")
    axs[i, 2].axis("off")

    # Φίλτρο Prewitt με threshold ανά εικόνα
    prewitt_edges = prewitt_edge_detection(image, prewitt_thresholds[i])
    axs[i, 3].imshow(prewitt_edges, cmap="gray")
    axs[i, 3].set_title("Φίλτρο Prewitt")
    axs[i, 3].axis("off")

plt.tight_layout()
plt.show()
