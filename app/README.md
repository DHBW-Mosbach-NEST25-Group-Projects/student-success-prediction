# Streamlit demo

Build a single page that lets a visitor choose an example student profile, edit a few fields, and see the selected first-semester model’s prediction. Use illustrative example profiles.

Agree on required model inputs, category values, and the exported pipeline format with the data and model owners. Use the exported pipeline for preprocessing and inference. Check that the same example yields the same prediction in training code and the deployed app. Verify the deployed link in a signed-out browser, then add it to the root README.

## Local run

From the repository root:

```bash
streamlit run app/streamlit_app.py
```

## Prediction parity check

Use the merged Random Forest first-semester artifact and compare it to Person B's held-out predictions:

```bash
python app/verify_prediction_parity.py
```

Optionally verify a specific held-out row:

```bash
python app/verify_prediction_parity.py --row-id 1853
```

The check passes only if the serialized pipeline prediction matches the expected value in `results/held_out_predictions.csv` for the same row.

## Deploy checklist (Person C)

Before deploy:

```bash
python -m pytest tests -q
python app/verify_prediction_parity.py
```

Deploy target app entrypoint: `app/streamlit_app.py`

After deploy:

1. Open the public URL in a signed-out browser window.
2. Select a profile and run prediction.
3. Confirm the app responds without missing-file errors.
4. Add the public URL to `README.md`.
