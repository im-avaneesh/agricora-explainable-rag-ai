"""
services/tf_device_config.py
TensorFlow Device Configuration for Agricora AI.

Ensures reliable and stable execution on macOS Apple Silicon.
By default, disables the Apple Metal GPU pluggable device (MPS) to prevent
unstable kernel failures (such as MPSNDArrayConvolutionA14 internal parameter selection errors)
during backward automatic differentiation in Grad-CAM.
"""

import os
import sys

_CONFIGURED = False

def configure_tf_devices(force_cpu: bool = True):
    """
    Configures TensorFlow device visibility and environment settings.
    Must be called before any TensorFlow device initialization or model loading.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    # Ensure project-local .keras is used if KERAS_HOME is not explicitly set
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    local_keras = os.path.join(base_dir, '.keras')
    if os.path.isdir(local_keras):
        os.environ.setdefault('KERAS_HOME', local_keras)

    # Minimize redundant TensorFlow C++ internal log spam
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

    # Check whether user explicitly requested Apple Metal GPU acceleration
    enable_metal = os.environ.get('TF_ENABLE_METAL', '0').strip().lower() in ('1', 'true', 'yes')

    import tensorflow as tf

    if not enable_metal and force_cpu:
        try:
            # Hide GPU devices so TensorFlow exclusively uses CPU
            tf.config.set_visible_devices([], 'GPU')
            print("[TF CONFIG] Apple Metal GPU disabled. TensorFlow configured for stable CPU execution.")
        except Exception as e:
            print(f"[TF CONFIG] Notice: Could not modify visible devices ({e}).")
    else:
        print("[TF CONFIG] Apple Metal GPU acceleration enabled by TF_ENABLE_METAL environment variable.")

    visible_gpus = tf.config.get_visible_devices('GPU')
    visible_cpus = tf.config.get_visible_devices('CPU')
    print(f"[TF CONFIG] Active visible devices -> CPU: {[d.name for d in visible_cpus]}, GPU: {[d.name for d in visible_gpus]}")
    
    _CONFIGURED = True
    return visible_gpus
