import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv")

models = {
    "logistic": LogisticRegression(),
    "random_forest": RandomForestClassifier(),
    "xgboost": XGBClassifier()
}

best_model = None
best_score = 0

for name, model in models.items():

    with mlflow.start_run(run_name=name):

        model.fit(X_train, y_train.values.ravel())

        score = model.score(X_train, y_train)

        mlflow.log_metric("accuracy", score)
        mlflow.sklearn.log_model(model, name)

        if score > best_score:
            best_score = score
            best_model = model

joblib.dump(best_model, "models/best_model.pkl")

print("Training finished")