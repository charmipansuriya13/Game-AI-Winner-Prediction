from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
from pathlib import Path

app = Flask(__name__)

# -------------------------------------------------
# LOAD TRAINED MODEL
# -------------------------------------------------

MODEL_PATH = Path("pubg_winplace_model.pkl")
FEATURES_PATH = Path("pubg_feature_names.pkl")

try:
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    print("Model loaded successfully.")
    print("Number of features:", len(feature_names))

except Exception as e:
    model = None
    feature_names = None
    print("Error loading model:", e)


# -------------------------------------------------
# DEFAULT VALUES
# -------------------------------------------------

DEFAULTS = {
    "assists": 0,
    "boosts": 0,
    "damageDealt": 0,
    "DBNOs": 0,
    "headshotKills": 0,
    "heals": 0,
    "killPlace": 100,
    "killPoints": 0,
    "kills": 0,
    "killStreaks": 0,
    "longestKill": 0,
    "matchDuration": 1800,
    "maxPlace": 50,
    "rankPoints": 0,
    "revives": 0,
    "rideDistance": 0,
    "roadKills": 0,
    "swimDistance": 0,
    "teamKills": 0,
    "vehicleDestroys": 0,
    "walkDistance": 1000,
    "weaponsAcquired": 3,
    "winPoints": 0
}


# -------------------------------------------------
# MATCH TYPE OPTIONS
# -------------------------------------------------

def get_match_types():

    if feature_names is None:
        return []

    match_types = []

    for feature in feature_names:

        if feature.startswith("matchType_"):
            match_types.append(
                feature.replace("matchType_", "")
            )

    return match_types


# -------------------------------------------------
# HOME PAGE
# -------------------------------------------------

@app.route("/")
def home():

    match_types = get_match_types()

    return render_template(
        "index.html",
        match_types=match_types,
        model_ready=model is not None,
        defaults=DEFAULTS
    )


# -------------------------------------------------
# PREDICTION
# -------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    # Check model
    if model is None:

        return jsonify({
            "error": "Model could not be loaded."
        }), 500

    try:

        data = request.get_json()

        # Create empty input row
        input_data = {}

        # -------------------------------------------------
        # CREATE ALL FEATURES IN SAME ORDER AS TRAINING
        # -------------------------------------------------

        for feature in feature_names:

            # One-hot encoded matchType columns
            if feature.startswith("matchType_"):

                input_data[feature] = 0

            else:

                value = data.get(
                    feature,
                    DEFAULTS.get(feature, 0)
                )

                try:
                    input_data[feature] = float(value)

                except:

                    input_data[feature] = 0.0


        # -------------------------------------------------
        # MATCH TYPE
        # -------------------------------------------------

        selected_match = data.get(
            "matchType",
            ""
        )

        match_column = "matchType_" + selected_match

        if match_column in input_data:

            input_data[match_column] = 1


        # -------------------------------------------------
        # CREATE DATAFRAME
        # -------------------------------------------------

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_names
        )


        # -------------------------------------------------
        # PREDICT
        # -------------------------------------------------

        prediction = model.predict(input_df)[0]

        # Keep prediction between 0 and 1
        prediction = max(
            0,
            min(1, float(prediction))
        )

        percentage = prediction * 100


        # -------------------------------------------------
        # RETURN RESULT
        # -------------------------------------------------

        return jsonify({

            "success": True,

            "winPlacePerc": prediction,

            "percentage": percentage

        })


    except Exception as e:

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500


# -------------------------------------------------
# HEALTH CHECK
# -------------------------------------------------

@app.route("/health")
def health():

    return jsonify({

        "status": "OK",

        "model_loaded": model is not None,

        "features_loaded": feature_names is not None,

        "number_of_features":
            len(feature_names)
            if feature_names
            else 0

    })


# -------------------------------------------------
# FEATURE IMPORTANCE
# -------------------------------------------------

@app.route("/feature-importance")
def feature_importance():

    if model is None:

        return jsonify({
            "error": "Model is not loaded."
        }), 500


    # Gradient Boosting has feature_importances_
    if not hasattr(
        model,
        "feature_importances_"
    ):

        return jsonify({

            "error":
            "Feature importance is not available."

        }), 400


    importance_data = []

    for feature, importance in zip(
        feature_names,
        model.feature_importances_
    ):

        importance_data.append({

            "feature": feature,

            "importance": float(
                importance
            )

        })


    # Sort highest to lowest
    importance_data.sort(
        key=lambda x: x["importance"],
        reverse=True
    )


    # Return top 15
    return jsonify(
        importance_data[:15]
    )


# -------------------------------------------------
# RUN APPLICATION
# -------------------------------------------------

if __name__ == "__main__":

    print("-------------------------------------")
    print("PUBG WinPlace Prediction System")
    print("-------------------------------------")

    if model is not None:

        print("Model: Loaded successfully")

    else:

        print("Model: NOT loaded")

    print(
        "Starting Flask server..."
    )

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )