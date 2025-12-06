from .encryption import create_ckks_context, encrypt_vector
from .model import encrypted_linear, plaintext_linear, WEIGHTS, BIAS
from .utils import sigmoid
import numpy as np

def run_privacy_pipeline(raw_features):
    """
    Run both plaintext and encrypted pipelines for comparison
    Returns results from both to demonstrate they produce identical outputs
    """
    logs = {}
    
    # Store raw input
    logs["raw_features"] = raw_features.copy()
    logs["feature_array"] = raw_features.tolist()
    
    # PLAINTEXT PIPELINE (for comparison)
    logs["plaintext_steps"] = {}
    
    # Step 1: Show feature * weight multiplication
    feature_contributions = raw_features * WEIGHTS
    logs["plaintext_steps"]["feature_weights"] = WEIGHTS.tolist()
    logs["plaintext_steps"]["feature_contributions"] = feature_contributions.tolist()
    logs["plaintext_steps"]["weighted_sum"] = np.sum(feature_contributions)
    
    # Step 2: Add bias
    z_plain = plaintext_linear(raw_features)
    logs["plaintext_steps"]["bias"] = BIAS
    logs["plaintext_steps"]["z_value"] = z_plain
    
    # Step 3: Apply sigmoid
    risk_plain = sigmoid(z_plain)
    logs["plaintext_steps"]["risk_score"] = risk_plain
    
    # ENCRYPTED PIPELINE
    logs["encrypted_steps"] = {}
    
    # Step 1: Create encryption context
    context = create_ckks_context()
    logs["encrypted_steps"]["context_info"] = "CKKS context created (poly_modulus_degree=8192, scale=2^40)"
    
    # Step 2: Encrypt input features
    enc_x = encrypt_vector(context, raw_features)
    logs["encrypted_steps"]["encrypted_input_full"] = str(enc_x)
    logs["encrypted_steps"]["encryption_note"] = "Original features are now hidden in ciphertext"
    
    # Step 3: Compute linear model on encrypted data
    logs["encrypted_steps"]["weights"] = WEIGHTS.tolist()
    logs["encrypted_steps"]["bias"] = BIAS
    enc_z = encrypted_linear(enc_x)
    logs["encrypted_steps"]["encrypted_result_full"] = str(enc_z)
    logs["encrypted_steps"]["computation_note"] = "Dot product and addition performed on encrypted data"
    
    # Step 4: Decrypt only the final z value
    z_encrypted = enc_z.decrypt()[0]
    logs["encrypted_steps"]["decrypted_z"] = z_encrypted
    
    # Step 5: Apply sigmoid
    risk_encrypted = sigmoid(z_encrypted)
    logs["encrypted_steps"]["risk_score"] = risk_encrypted
    
    # COMPARISON
    logs["comparison"] = {
        "z_difference": abs(z_plain - z_encrypted),
        "risk_difference": abs(risk_plain - risk_encrypted),
        "match": abs(z_plain - z_encrypted) < 0.001
    }
    
    return risk_encrypted, logs