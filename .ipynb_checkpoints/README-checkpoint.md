# PUBG WinPlace Predictor — Flask Web App

This web app connects the trained Gradient Boosting Regressor from the PUBG project to a frontend.

## 1. Put your trained model files here

The project folder must contain:

- `pubg_winplace_model.pkl`
- `pubg_feature_names.pkl`

The first file is created by:

```python
joblib.dump(final_model, 'pubg_winplace_model.pkl')
```

The second is created by:

```python
joblib.dump(x_train.columns.tolist(), 'pubg_feature_names.pkl')
```

## 2. Install dependencies

Open Command Prompt in this folder:

```bash
pip install -r requirements.txt
```

## 3. Start the backend

```bash
python app.py
```

You should see a local Flask address such as:

`http://127.0.0.1:5000`

Open it in Chrome.

## 4. How the connection works

Frontend:
- `templates/index.html`
- `static/style.css`

Backend:
- `app.py`

Prediction flow:

Browser form
-> POST `/predict`
-> Flask
-> loads saved Gradient Boosting model
-> creates a DataFrame with the exact training feature order
-> model.predict()
-> returns JSON
-> webpage displays predicted `winPlacePerc`

The app also exposes:
- `/health` for model status
- `/feature-importance` for the top model features

## Important

The model was trained to predict `winPlacePerc`, which is a continuous placement percentile. The webpage therefore labels the output as a placement percentile rather than a literal probability of winning.
