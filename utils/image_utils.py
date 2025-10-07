# utils/image_utils.py

from PIL import Image, ImageFilter, ImageOps
import numpy as np

def rotate_image(pil_image, angle):
    """
    Rotate the image by a given angle (in degrees).
    """
    return pil_image.rotate(angle, expand=True)

def resize_image(pil_image, scale=0.5):
    """
    Resize the image by a scale factor.
    scale < 1 -> smaller, scale > 1 -> bigger
    """
    width, height = pil_image.size
    new_size = (int(width * scale), int(height * scale))
    return pil_image.resize(new_size)

def grayscale_image(pil_image):
    """
    Convert image to grayscale.
    """
    return ImageOps.grayscale(pil_image)

def blur_image(pil_image, radius=2):
    """
    Apply Gaussian blur with specified radius.
    """
    return pil_image.filter(ImageFilter.GaussianBlur(radius))

def sharpen_image(pil_image):
    """
    Sharpen the image.
    """
    return pil_image.filter(ImageFilter.SHARPEN)

def image_to_array(pil_image):
    """
    Convert PIL image to NumPy array (needed for SSIM).
    """
    return np.array(pil_image)
