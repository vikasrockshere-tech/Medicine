# Cardiac Risk and Heart-Sound Prototype

An educational Streamlit project combining a clinical-marker risk demo with a
basic heart-sound recording and waveform viewer.

## Features

- Explore a heart-failure risk model using the bundled public UCI dataset.
- Record audio with a browser microphone or upload an uncompressed 16-bit PCM
  WAV file.
- Play back a recording and inspect its waveform. Stereo audio is displayed as
  mono.

The audio viewer does not classify heart sounds or detect disease. This project
is not a medical device and must not be used for diagnosis or treatment. Do not
upload identifiable patient recordings. A phone microphone may not capture
clinically useful sounds.

## Run locally

From this directory, create and activate a virtual environment, install the
requirements, then start Streamlit:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Browser microphone permission is
required to record audio.
