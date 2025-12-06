def local_explanation(feature_count):
    return f"""
**Privacy-Preserving Machine Learning Workflow:**

1. INPUT ENCRYPTION
   - Entered {feature_count} numeric health features
   - Features are encrypted using CKKS homomorphic encryption scheme
   - Produces ciphertext that completely hides the original values
   - Encryption happens client-side before transmission

2. ENCRYPTED COMPUTATION
   - The ML model (logistic regression) computes directly on encrypted data
   - Mathematical operations (dot product, addition) work on ciphertext
   - Model weights are applied without decrypting patient data
   - Server never sees or accesses raw sensitive information

3. SELECTIVE DECRYPTION
   - Only the final z-score is decrypted (not the raw features)
   - Sigmoid function applied to convert z-score to risk probability
   - Result is a number between 0 and 1 indicating risk level

4. SECURITY GUARANTEES
   - Patient data remains encrypted throughout inference
   - Even if server is compromised, raw data stays protected
   - Compliant with privacy regulations (HIPAA, GDPR)
   - No trusted third party required

**Technical Details:**
- Encryption Scheme: CKKS (supports approximate arithmetic on real numbers)
- Security Level: 128-bit (polynomial modulus degree = 8192)
- Operations Supported: Addition, multiplication, dot products on encrypted data
- Performance Trade-off: Slower computation in exchange for privacy

**Real-World Applications:**
- Medical diagnosis without exposing patient records
- Financial risk assessment with sensitive data protection
- Biometric authentication preserving user privacy
- Secure cloud-based ML services
"""