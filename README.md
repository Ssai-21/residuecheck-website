---
title: ResidueCheck
emoji: 🧪
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.13"
app_file: app.py
pinned: false
license: mit
short_description: Which food samples should go to the lab first?
---

# ResidueCheck

ICT336 Machine Learning course project (Rangsit International College, Group Cloud, Section 131).

**User and decision:** a food-safety inspector deciding which samples to send to the lab first.
**Model:** scikit-learn Pipeline + Random Forest (tuned with GridSearchCV), trained on USDA Pesticide Data Program samples 2022–2024.
**Test result:** macro-F1 0.821 vs 0.392 for a DummyClassifier baseline.

## Files
| File | What it is |
|---|---|
| `app.py` | Gradio website: input form, prediction, comparison chart, about-the-model, data source and limits |
| `model/residuecheck_model.joblib` | Fitted pipeline exported by the notebook |
| `model/model_info.json` | Test scores, fairness check and input choices from the same notebook run |
| `model/requirements.txt` | Library versions of the notebook run |
| `requirements.txt` | Packages the Space installs (same versions as the notebook run) |

## Run locally
```bash
pip install -r requirements.txt
python app.py
```
Then open http://localhost:7860.

## Deploy on Render
Web Service from this GitHub repo · Runtime: Python · Build command: `pip install -r requirements.txt` ·
Start command: `python app.py` · Instance type: Free. The app reads Render's `$PORT`; Python version is set in `.python-version`.

## Data
USDA AMS Pesticide Data Program, database files 2022–2024 — https://www.ams.usda.gov/datasets/pdp/pdpdata (U.S. government work, public domain). No personal data.

## Privacy
The app does not store what users type: no flagging, no database, no input logging.
