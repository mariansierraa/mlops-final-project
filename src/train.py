import os
import sys
from pathlib import Path

# Allow running script directly: python src/train.py
if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from mlflow.models import infer_signature
import joblib

from src.config import get_config
from src.preprocess import preprocess
from src.evaluate import evaluate_model


def main():
    config = get_config()

    # --- Configurar MLflow ---
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    # --- Preprocesar ---
    X, y = preprocess()

    # --- Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["train"]["test_size"],
        random_state=42,
        stratify=y
    )

    # --- Hiperparámetros ---
    model_params = config["model"]["params"]

    with mlflow.start_run(run_name="github-train") as run:
        # Loguear parámetros
        mlflow.log_params(model_params)
        mlflow.log_param("model_type", config["model"]["type"])
        mlflow.log_param("test_size", config["train"]["test_size"])
        mlflow.log_param("dataset_rows", len(X))

        # --- Entrenar ---
        model = RandomForestClassifier(**model_params)
        model.fit(X_train, y_train)

        # --- Evaluar ---
        metrics = evaluate_model(model, X_test, y_test)
        for metric_name, value in metrics.items():
            mlflow.log_metric(metric_name, value)

        # --- Firma y ejemplo de entrada ---
        signature = infer_signature(X_train, model.predict(X_train))
        input_example = X_train.iloc[:5]

        # --- Loguear modelo (se registra automáticamente en Model Registry) ---
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=config["mlflow"]["model_name"]
        )

        # --- Guardar localmente también ---
        joblib.dump(model, "model.pkl")

        print(f"\nRun completado. ID: {run.info.run_id}")
        print(f"Modelo registrado en MLflow Registry: {config['mlflow']['model_name']}")


if __name__ == "__main__":
    main()