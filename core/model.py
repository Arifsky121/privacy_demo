import numpy as np

WEIGHTS = np.array([0.04, 0.02, 0.03, 0.01, 0.05], dtype=float)
BIAS = -5.0

def plaintext_linear(x):
    """Compute linear model on plaintext data"""
    z = np.dot(x, WEIGHTS) + BIAS
    return z

def encrypted_linear(enc_x):
    """Compute linear model on encrypted data"""
    enc_z = enc_x.dot(WEIGHTS.tolist())
    enc_z = enc_z + BIAS
    return enc_z