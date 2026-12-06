# Hill Station Explorer 🏔️

A Travel Suitability Predictor for Hill Stations using Satellite Imagery and Machine Learning.

## Architecture
```text
[User] -> [Streamlit App]
              |
              +-> [Satellite Data Ingestion (Planet/Fallback)]
              |
              +-> [Terrain Classification (Swin Transformer)]
              |
              +-> [AHP Engine (Suitability Score)]
              |
              +-> [Historical Validation (Anomaly Detection)]
              |
              +-> [Map Renderer (Folium)]
```

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Methodology
- Uses a Swin Transformer to classify terrain.
- Computes suitability via Analytic Hierarchy Process (AHP).
- Evaluates Safety, Weather, Accessibility, and Scenic Value.
- Compares against 10-year historical baselines.
