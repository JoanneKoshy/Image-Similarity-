# app.py

import streamlit as st
from PIL import Image
from utils import image_utils, similarity_utils

st.set_page_config(page_title="Image Similarity Scorer", layout="wide")
st.title("🖼️ Image Similarity Scorer")

# -------------------------------
# 1️⃣ Upload Original Image
# -------------------------------
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    original = Image.open(uploaded_file)
    st.subheader("Original Image")
    st.image(original, use_column_width=True)

    # -------------------------------
    # 2️⃣ Create Altered Versions
    # -------------------------------
    st.subheader("Altered Versions")

    altered_images = {}
    
    # Rotate images
    for angle in [1, 10, 17]:
        altered_images[f"Rotate {angle}°"] = image_utils.rotate_image(original, angle)
    
    # Resize
    altered_images["Resize 50%"] = image_utils.resize_image(original, 0.5)
    altered_images["Resize 150%"] = image_utils.resize_image(original, 1.5)
    
    # Grayscale
    altered_images["Grayscale"] = image_utils.grayscale_image(original)
    
    # Blur & Sharpen
    altered_images["Blur"] = image_utils.blur_image(original, radius=2)
    altered_images["Sharpen"] = image_utils.sharpen_image(original)
    
    # Display altered images
    cols = st.columns(3)
    for i, (name, img) in enumerate(altered_images.items()):
        with cols[i % 3]:
            st.image(img, caption=name, use_column_width=True)
    
    # -------------------------------
    # 3️⃣ Compute Similarity Scores
    # -------------------------------
    st.subheader("Similarity Scores (0 = different, 1 = identical)")
    data = []
    for name, img in altered_images.items():
        phash_score = similarity_utils.phash_similarity(original, img)
        dhash_score = similarity_utils.dhash_similarity(original, img)
        ssim_score = similarity_utils.ssim_similarity(original, img)
        data.append({
            "Alteration": name,
            "pHash": round(phash_score, 3),
            "dHash": round(dhash_score, 3),
            "SSIM": round(ssim_score, 3)
        })
    
    st.table(data)
