# TOF Gene Expression Explorer

An educational Streamlit app for exploring differential-expression results related to Tetralogy of Fallot (TOF). It includes a demo table, volcano plot, gene lookup, and CSV/TSV upload for GEO2R-style results.

The built-in data is synthetic demo data, not a clinical dataset. This app is for research and education only and is not intended for diagnosis or treatment.

## Run locally

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Upload a CSV or TSV with gene, log2 fold-change, and p-value columns to explore your own differential-expression results.
