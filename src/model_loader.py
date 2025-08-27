import tensorflow as tf
import os
from .config import MODEL_TYPE, SERVER_PREFIX, CACHE_DIR

def configure_gpu():
    """Configure TensorFlow to use GPU if available."""
    print("Configuring GPU settings")
    # Get list of available GPUs
    gpus = tf.config.list_physical_devices('GPU')
    print(f"Found {len(gpus)} GPUs")
    
    # Set device to GPU if available, else CPU
    device = '/GPU:0' if gpus else '/CPU:0'
    print(f"Selected device: {device}")
    
    if gpus:
        try:
            # Restrict TensorFlow to use only the first GPU
            tf.config.set_visible_devices(gpus[0], 'GPU')
            print(f"Set visible device to GPU: {gpus[0].name}")
            # Enable memory growth to avoid allocating all GPU memory
            tf.config.experimental.set_memory_growth(gpus[0], True)
            print("Enabled memory growth for GPU")
        except RuntimeError as e:
            print(f"Error setting up GPU: {e}")
    else:
        print("No GPU found, falling back to CPU")
    return device

def download_model():
    """Download and load the Metrabs model."""
    print("Starting model download process")
    # Define path for model storage
    model_path = os.path.join(CACHE_DIR, MODEL_TYPE)
    print(f"Model path set to: {model_path}")
    
    # Check if model already exists
    if os.path.exists(model_path):
        print(f"Model already exists at: {model_path}")
        return model_path
    
    try:
        # Download and extract model from server
        print(f"Downloading model from {SERVER_PREFIX}/{MODEL_TYPE}_20211019.zip")
        model_zippath = tf.keras.utils.get_file(
            origin=f'{SERVER_PREFIX}/{MODEL_TYPE}_20211019.zip',
            extract=True, cache_subdir='models')
        print(f"Model zip downloaded to: {model_zippath}")
        model_path = os.path.join(os.path.dirname(model_zippath), MODEL_TYPE)
        print(f"Model extracted to: {model_path}")
    except Exception as e:
        print(f"Error downloading model: {e}")
        raise
    return model_path

def load_model():
    """Load the Metrabs model on the appropriate device."""
    # Configure device (GPU or CPU)
    device = configure_gpu()
    print(f"Using device {device} for model loading")
    # Load model within device context
    with tf.device(device):
        model = tf.saved_model.load(download_model())
        print("Model loaded successfully")
    return model, device