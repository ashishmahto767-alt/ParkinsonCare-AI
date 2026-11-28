# ParkinsonCare AI

An educational Parkinson's screening and symptom-monitoring prototype built
with Flask, SQLite, and scikit-learn. It is not a medical device and must not
be used to diagnose, rule out, or treat a condition.

## Features

- Local account registration and sign-in with hashed passwords.
- Daily self-reported symptom check-ins and a personal trend view.
- Optional demonstration using the UCI Parkinsons voice research dataset.
- Manual or batch CSV research-feature screening, with saved results in the printable report.
- Per-feature symptom trend chart, one-click UCI sample fills, and model-contribution summaries.
- User-selectable light, dark, and high-contrast themes with font preferences saved in the browser.
- Browser recording or local audio selection, converted to WAV for temporary pitch, jitter, and shimmer estimates; raw audio is not stored.
- A separate experimental three-feature UCI subset model for voice estimates; not validated on browser audio or for clinical use.
- Printable personal-history summaries (use the browser's Print / Save as PDF).
- Optional browser check-in reminders while the dashboard remains open.

Use fictional data only. Do not enter real patient identifiers or rely on model
outputs for health decisions. The prototype is not designed for real patient
records, clinical care, or production health-data storage.

## Run locally

Use Python 3.10 or later:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python app.py
```

Open `http://127.0.0.1:5000`. The app creates its SQLite database under Flask's
`instance` directory. Set `SECRET_KEY` in your environment to keep login
sessions valid across local restarts.

## Enable the research model demo

The app does not fabricate a prediction when the model is missing. To download
the public dataset and train the educational model:

```powershell
python dataset\download_dataset.py
python model\train_model.py
```

The source dataset is the UCI Parkinsons dataset by Max Little:
https://doi.org/10.24432/C59C74 (CC BY 4.0). The training script uses
participant-grouped cross-validation to avoid placing recordings from the same
participant in both training and validation folds. Its metrics are not
clinical validation, and its output is not a diagnosis or personal risk score.

The screening page accepts numeric research voice-feature values manually or
from a CSV with one or more rows. Download the sample CSV template from the
screening page for the exact required feature headers. Additional columns are
ignored. Each row is screened independently; the app saves the sanitized
filename, predicted model class, model-reported probability, and timestamp,
but not the uploaded feature values. Results appear in the printable personal
history report. Probabilities are model outputs, not medical-risk estimates.
The manual form's sample-fill buttons use actual UCI example rows for interface
demonstration only. The reported top features are model contributions, not
clinical explanations. The dashboard chart and report averages reflect
self-reported scores only. This prototype does not extract features from
audio; do not guess values.

## Tests

```powershell
python -m unittest discover -s tests
```

## Deploying to Render

The included `render.yaml` downloads the public research dataset and trains the
demo model during the build. Render's free service filesystem and this
prototype's SQLite database are ephemeral; data can be lost when an instance
is replaced or a deployment changes. Do not deploy this version for patient
use or store real health data. A real service needs an appropriately secured,
persistent database, a privacy and security review, access controls, retention
and deletion policies, and clinical/regulatory review.

Set no real patient information in issues, logs, or test data. Never commit
`.env`, secrets, the database, or downloaded data.
