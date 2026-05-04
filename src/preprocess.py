import os
import pandas as pd
import requests
from sklearn.preprocessing import StandardScaler
from src.config import get_config


def download_data(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Si el archivo ya existe localmente, no intentar descargar
    if os.path.exists(path):
        print(f"Usando archivo local: {path}")
        return

    print(f"Descargando desde: {url}")
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
        print(f"Descargado exitosamente: {path}")
    except Exception as e:
        print(f"ERROR al descargar: {e}")
        print(f"\n>>> POR FAVOR: Descarga el archivo manualmente y colócalo en: {path}")
        print(">>> URL sugerida: "
              "https://www.kaggle.com/datasets/uciml/"
              "heart-disease-original-dataset")
        raise


def preprocess():
    config = get_config()
    download_data(config["data"]["url"], config["data"]["raw_path"])

    df = pd.read_csv(config["data"]["raw_path"])
    df = df.dropna()

    target = config["train"]["target_column"]
    X = df.drop(columns=[target])
    y = df[target]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    processed = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)
    os.makedirs(os.path.dirname(config["data"]["processed_path"]), exist_ok=True)
    processed.to_csv(config["data"]["processed_path"], index=False)
    print(f"Procesado guardado: {config['data']['processed_path']}")

    return X_scaled, y
