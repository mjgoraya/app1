# app.py

import streamlit as st
from PIL import Image
import pytesseract
import numpy as np
import cv2

# Set Tesseract path
pytesseract.pytesseract.tesseract_cmd = r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'

st.title("Handwritten Notes to Digital Text Converter")
st.write("Upload an image of your notes, and it will be converted to editable text.")

# File uploader
uploaded_file = st.file_uploader("Choose a notes image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Open the image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Notes Image", use_column_width=True)
    
    # Convert image to numpy array for EasyOCR
    image_np = np.array(image)
    # Convert to grayscale
    if len(image_np.shape) == 3:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    # Apply Gaussian blur to reduce noise
    image_np = cv2.GaussianBlur(image_np, (3, 3), 0)
    # Apply thresholding for better OCR
    _, image_np = cv2.threshold(image_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Morphological closing to fill gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    image_np = cv2.morphologyEx(image_np, cv2.MORPH_CLOSE, kernel)
    # Resize if too large to avoid memory issues
    height, width = image_np.shape[:2]
    max_size = 800
    if width > max_size or height > max_size:
        if width > height:
            new_width = max_size
            new_height = int(height * max_size / width)
        else:
            new_height = max_size
            new_width = int(width * max_size / height)
        image_np = cv2.resize(image_np, (new_width, new_height))
    
    # Display the processed image
    processed_image = Image.fromarray(image_np)
    st.image(processed_image, caption="Processed Image for OCR", use_column_width=True)
    
    # Convert image to text using Tesseract
    st.write("Converting image to text...")
    text = pytesseract.image_to_string(processed_image)
    
    # Display extracted text
    st.subheader("Extracted Text")
    st.text_area("Your digital text:", value=text, height=300)
