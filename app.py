import streamlit as st
import numpy as np

from core.pipeline import run_privacy_pipeline
from core.explain import local_explanation

FEATURE_NAMES = ["Age", "Cholesterol", "Blood Pressure", "Max HR", "Oldpeak"]

def main():
    st.title("Privacy-Preserving ML Demo")
    st.write("Side-by-side comparison of plaintext vs encrypted ML inference to demonstrate identical results while preserving privacy.")
    
    st.divider()
    st.subheader("Step 1: Enter Patient Health Features")

    cols = st.columns(len(FEATURE_NAMES))
    inputs = []
    defaults = [55, 240, 130, 150, 2.3]

    for i, name in enumerate(FEATURE_NAMES):
        inputs.append(
            cols[i].number_input(name, value=float(defaults[i]), format="%.2f")
        )

    if st.button("Run Prediction (Both Pipelines)"):
        raw_features = np.array(inputs, dtype=float)
        
        risk, logs = run_privacy_pipeline(raw_features)
        
        st.divider()
        st.header("Pipeline Comparison: Plaintext vs Encrypted")
        
        # Create two columns for side-by-side comparison
        col1, col2 = st.columns(2)
        
        # LEFT COLUMN: PLAINTEXT PIPELINE
        with col1:
            st.subheader("PLAINTEXT PIPELINE")
            st.caption("(Traditional ML - Data is exposed)")
            
            st.write("**Step 1: Raw Input Features**")
            for i, name in enumerate(FEATURE_NAMES):
                st.text(f"{name}: {logs['feature_array'][i]}")
            
            st.write("**Step 2: Linear Model Computation**")
            st.text("Formula: z = w1*x1 + w2*x2 + w3*x3 + w4*x4 + w5*x5 + bias")
            st.text("")
            st.text("Feature Contributions:")
            for i, name in enumerate(FEATURE_NAMES):
                contrib = logs['plaintext_steps']['feature_contributions'][i]
                weight = logs['plaintext_steps']['feature_weights'][i]
                feature_val = logs['feature_array'][i]
                st.text(f"  {name}: {feature_val} * {weight} = {contrib:.4f}")
            
            st.text("")
            weighted_sum = logs['plaintext_steps']['weighted_sum']
            bias = logs['plaintext_steps']['bias']
            z_plain = logs['plaintext_steps']['z_value']
            st.text(f"Weighted Sum: {weighted_sum:.4f}")
            st.text(f"Bias: {bias}")
            st.text(f"z = {weighted_sum:.4f} + {bias} = {z_plain:.4f}")
            
            st.write("**Step 3: Apply Sigmoid Activation**")
            risk_plain = logs['plaintext_steps']['risk_score']
            st.text(f"sigmoid({z_plain:.4f}) = {risk_plain:.6f}")
            
            st.success(f"FINAL HEART DISEASE RISK: {risk_plain:.6f}")
            
            st.warning("PRIVACY ISSUE: All raw data visible during computation")
        
        # RIGHT COLUMN: ENCRYPTED PIPELINE
        with col2:
            st.subheader("ENCRYPTED PIPELINE")
            st.caption("(Privacy-Preserving ML - Data is protected)")
            
            st.write("**Step 1: Encrypt Input Features**")
            st.text(f"Raw features: {logs['feature_array']}")
            st.text("")
            st.text("After Encryption:")
            st.text("Type: CKKSVector (Homomorphic Encrypted)")
            st.text("Encrypted representation (ciphertext):")
            st.code(logs['encrypted_steps']['encrypted_input_full'], language=None)
            st.info(logs['encrypted_steps']['encryption_note'])
            
            st.write("**Step 2: Compute on Encrypted Data**")
            st.text("Same formula: z = w*x + b")
            st.text("BUT computed on ciphertext")
            st.text("")
            st.text("Weights (public): " + str(logs['encrypted_steps']['weights']))
            st.text("Bias (public): " + str(logs['encrypted_steps']['bias']))
            st.text("")
            st.text("After Encrypted Computation:")
            st.text("Type: CKKSVector (Still Encrypted)")
            st.text("Encrypted result (ciphertext):")
            st.code(logs['encrypted_steps']['encrypted_result_full'], language=None)
            st.info(logs['encrypted_steps']['computation_note'])
            
            st.write("**Step 3: Decryption Process**")
            st.text("Before Decryption:")
            st.text("  Encrypted z (CKKSVector ciphertext)")
            st.text("  Data is completely hidden and unreadable")
            st.text("")
            st.text("Applying Decryption Key...")
            st.text("")
            st.text("After Decryption:")
            z_enc = logs['encrypted_steps']['decrypted_z']
            st.text(f"  Decrypted z = {z_enc:.6f}")
            st.text(f"  (Original plaintext z = {logs['plaintext_steps']['z_value']:.6f})")
            st.text(f"  Difference: {abs(z_enc - logs['plaintext_steps']['z_value']):.10f}")
            st.info("Decryption reveals the computed result without exposing input features")
            
            st.write("**Step 4: Apply Sigmoid Activation**")
            risk_enc = logs['encrypted_steps']['risk_score']
            st.text(f"sigmoid({z_enc:.6f}) = {risk_enc:.8f}")
            
            st.success(f"FINAL HEART DISEASE RISK: {risk_enc:.8f}")
            
            st.success("PRIVACY PROTECTED: Raw features never exposed during computation")
        
        # COMPARISON SECTION
        st.divider()
        st.header("Verification: Results Match")
        
        comp = logs['comparison']
        
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Z-value Difference", f"{comp['z_difference']:.10f}")
        with col_b:
            st.metric("Heart Disease Risk Difference", f"{comp['risk_difference']:.10f}")
        with col_c:
            if comp['match']:
                st.success("RESULTS MATCH")
            else:
                st.error("MISMATCH DETECTED")
        
        st.write("**Key Insight:**")
        st.info(
            "Both pipelines produce identical results. The encrypted pipeline maintains "
            "the same mathematical accuracy while keeping sensitive patient data hidden "
            "throughout the computation process. Only the final risk score is revealed."
        )
        
        st.divider()
        st.subheader("How Privacy is Preserved")
        st.write(local_explanation(len(raw_features)))

if __name__ == "__main__":
    main()