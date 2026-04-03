import os
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from dotenv import load_dotenv
import keras
import tensorflow as tf

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load environment variables
load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "model")
LABELS_PATH = os.getenv("LABELS_PATH", "labels.txt")
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", 224))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.70))

@st.cache_resource
def load_prediction_model(model_path):
    """
    Load the Teachable Machine SavedModel using TFSMLayer (Keras 3 compatible).
    """
    try:
        tfsm_layer = keras.layers.TFSMLayer(
            model_path,
            call_endpoint="serving_default"
        )
        return tfsm_layer
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def load_labels(labels_path):
    """
    Read labels from labels.txt file.
    """
    try:
        with open(labels_path, "r") as f:
            labels = [line.strip() for line in f.readlines()]
        return labels
    except FileNotFoundError:
        st.error(f"Labels file not found at {labels_path}")
        return []

def preprocess_image(image, target_size):
    """
    Resize image to target_size, normalize, and expand dimensions.
    Uses the same preprocessing as Teachable Machine export.
    """
    size = (target_size, target_size)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    image_array = np.asarray(image)

    # Normalize using Teachable Machine formula: (image / 127.5) - 1
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    data = np.ndarray(shape=(1, target_size, target_size, 3), dtype=np.float32)
    data[0] = normalized_image_array

    return data

def make_prediction(image):
    """
    Predict the class of the input image.
    Returns "Unknown" if confidence is below threshold.
    """
    model = load_prediction_model(MODEL_PATH)
    labels = load_labels(LABELS_PATH)

    if model is None or not labels:
        return None, 0.0

    processed_image = preprocess_image(image, IMAGE_SIZE)

    # Convert to TensorFlow tensor
    input_tensor = tf.constant(processed_image)

    # TFSMLayer returns a dictionary of outputs
    result = model(input_tensor)

    # Extract the prediction array from the output dictionary
    if isinstance(result, dict):
        prediction = list(result.values())[0].numpy()
    else:
        prediction = result.numpy()

    index = np.argmax(prediction)
    confidence_score = prediction[0][index]

    # If confidence is too low, classify as Unknown
    if confidence_score < CONFIDENCE_THRESHOLD:
        return "Unknown", confidence_score

    predicted_label = labels[index]

    return predicted_label, confidence_score