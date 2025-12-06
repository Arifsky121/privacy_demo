# Privacy-Preserving ML Demo

A demonstration of privacy-preserving machine learning using homomorphic encryption. This application performs heart disease risk prediction while keeping patient data encrypted throughout the computation process.

## Overview

This project demonstrates the practical application of homomorphic encryption in healthcare ML. It provides a side-by-side comparison of:

- **Plaintext Pipeline**: Traditional ML where data is exposed during computation
- **Encrypted Pipeline**: Privacy-preserving ML using CKKS homomorphic encryption

Both pipelines produce identical results, proving that privacy can be maintained without sacrificing accuracy.

## Technologies Used

- **Streamlit**: Web interface framework
- **NumPy**: Numerical computation
- **TenSEAL**: Homomorphic encryption library (CKKS scheme)

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/Arifsky121/privacy_demo.git
   cd privacy_demo
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Run the application:
   ```
   streamlit run app.py
   ```

2. Open your browser and navigate to `http://localhost:8501`

3. Enter patient health features (Age, Cholesterol, Blood Pressure, Max HR, Oldpeak)

4. Click "Run Prediction (Both Pipelines)" to see the comparison

## Features

- Real-time comparison of plaintext vs encrypted computation
- Detailed step-by-step breakdown of both pipelines
- Verification that encrypted results match plaintext results
- Explanation of how privacy is preserved

## Requirements

- Python 3.8 or higher
- See requirements.txt for package dependencies

## License

This project is for educational purposes.

