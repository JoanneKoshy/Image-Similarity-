# utils/similarity_utils.py

from PIL import Image
import imagehash
from skimage.metrics import structural_similarity as ssim
import numpy as np

# -------------------------------
# Hash-based similarity
# -------------------------------

def phash_similarity(img1, img2):
    """
    Compute similarity between two PIL images using p-hash.
    Returns similarity score between 0 and 1 (1 = identical)
    """
    hash1 = imagehash.phash(img1)
    hash2 = imagehash.phash(img2)
    max_bits = hash1.hash.size  # number of bits in hash
    similarity = 1 - (hash1 - hash2) / max_bits
    return float(similarity)

def dhash_similarity(img1, img2):
    """
    Compute similarity between two PIL images using d-hash.
    Returns similarity score between 0 and 1 (1 = identical)
    """
    hash1 = imagehash.dhash(img1)
    hash2 = imagehash.dhash(img2)
    max_bits = hash1.hash.size
    similarity = 1 - (hash1 - hash2) / max_bits
    return float(similarity)

# -------------------------------
# SSIM similarity (pixel-based)
# -------------------------------

def ssim_similarity(img1, img2):
    """
    Compute SSIM similarity between two images.
    Images must be same size and grayscale (or 2D arrays)
    Returns similarity score between 0 and 1 (1 = identical)
    """
    # Convert to grayscale arrays if needed
    if img1.mode != 'L':
        img1 = img1.convert('L')
    if img2.mode != 'L':
        img2 = img2.convert('L')

    arr1 = np.array(img1)
    arr2 = np.array(img2)

    # Resize arr2 if shapes are different
    if arr1.shape != arr2.shape:
        from PIL import Image
        arr2 = np.array(img2.resize(img1.size))

    score = ssim(arr1, arr2)
    return float(score)
