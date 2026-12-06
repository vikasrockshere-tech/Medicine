# Heart Failure and Cardiovascular Risk Predictor

An educational Streamlit demonstration that trains a scikit-learn model and estimates cardiovascular risk from clinical input features.

By default, the app generates synthetic sample data. To use a real dataset, place a compatible `heart.csv` beside `app.py`. The app does not download patient data automatically.

This is not a medical device and is not intended for diagnosis or treatment. Its model and any displayed metrics are not clinically validated.

## Run locally

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit.
