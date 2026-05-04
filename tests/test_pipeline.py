import os
import pytest
from src.config import get_config
from src.preprocess import download_data, preprocess
from sklearn.ensemble import RandomForestClassifier


def test_config_loads():
    config = get_config()
    assert "data" in config
    assert "model" in config
    assert config["model"]["type"] == "RandomForestClassifier"


def test_dataset_downloads():
    config = get_config()
    download_data(config["data"]["url"], config["data"]["raw_path"])
    assert os.path.exists(config["data"]["raw_path"])


def test_preprocess_shape():
    X, y = preprocess()
    assert len(X) == len(y)
    assert len(X.columns) > 0
    assert not X.isnull().values.any()


def test_model_fits():
    X, y = preprocess()
    model = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(y)