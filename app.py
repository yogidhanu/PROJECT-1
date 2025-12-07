from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_absolute_error

app = Flask(__name__)

# ---------------------------------------------------
# Helper Functions
# ---------------------------------------------------

def detect_task_type(y):
    if pd.api.types.is_numeric_dtype(y):
        return "classification" if y.nunique() <= 10 else "regression"
    return "classification"


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline([
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])


def get_models(task_type):
    if task_type == "classification":
        return {
            "log_reg": LogisticRegression(max_iter=1000),
            "rf_classifier": RandomForestClassifier()
        }
    return {
        "lin_reg": LinearRegression(),
        "rf_regressor": RandomForestRegressor()
    }


# ---------------------------------------------------
# Main Route: Upload → Train → Download Model
# ---------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":

        file = request.files["csv_file"]
        target = request.form["target"]

        df = pd.read_csv(file)

        if target not in df.columns:
            return "❌ Target column not found!", 400

        X = df.drop(columns=[target])
        y = df[target]

        task_type = detect_task_type(y)
        preprocessor = build_preprocessor(X)
        models = get_models(task_type)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        best_model = None
        best_score = -np.inf

        # Train all models and select best
        for name, model in models.items():
            pipe = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            score = f1_score(y_test, y_pred, average="weighted") if task_type == "classification" \
                    else r2_score(y_test, y_pred)

            if score > best_score:
                best_score = score
                best_model = pipe

        # Save model
        joblib.dump(best_model, "best_model.joblib")

        return send_file("best_model.joblib", as_attachment=True)

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)