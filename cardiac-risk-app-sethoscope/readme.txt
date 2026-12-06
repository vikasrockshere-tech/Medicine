# ❤️ Machine Learning for Heart Failure Risk Stratification

## Overview

This project is an educational biomedical AI prototype that uses machine learning to estimate heart failure risk from routinely collected clinical biomarkers.

The application was developed using Python, Scikit-Learn, and Streamlit and is trained on the publicly available UCI Heart Failure Clinical Records Dataset. Users can explore how changes in physiological measurements such as ejection fraction, serum creatinine, and serum sodium influence the model's risk assessment.

The aim of this project is to demonstrate the intersection of biology, medicine, and artificial intelligence while highlighting the importance of responsible AI development in healthcare.

---

## Clinical Background

Heart failure is a condition in which the heart cannot pump blood effectively enough to meet the body's needs.

Clinicians often evaluate a combination of cardiovascular and biochemical markers when assessing patients, including:

- **Ejection Fraction (EF):** Measures how efficiently the

## Digital Stethoscope Prototype

The app also includes an educational heart-sound viewer. Record audio with a
microphone or upload an uncompressed 16-bit PCM WAV file to play it back and
view its waveform. Stereo recordings are displayed as a mono waveform.

This feature does not classify heart sounds, detect disease, or provide medical
advice. Do not upload identifiable patient recordings. A suitable contact
microphone or digital-stethoscope device may be needed for useful recordings;
a standard phone microphone is not a clinical instrument.

Run the app with `streamlit run app.py` after installing the dependencies in
`requirements.txt`. Microphone recording requires Streamlit 1.39 or newer and
browser microphone permission.