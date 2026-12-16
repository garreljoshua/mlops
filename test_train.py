import numpy as np
from sklearn.metrics import f1_score

from train import FEATURE_COLS, load_data, train_model


def test_data_shape_and_features():
    X_train, X_test, y_train, y_test = load_data("data/ai4i2020.csv")
    assert list(X_train.columns) == FEATURE_COLS
    assert X_train.shape[1] == 5
    assert X_test.shape[1] == 5
    assert len(X_train) + len(X_test) == 10000
    assert len(y_train) + len(y_test) == 10000


def test_data_no_missing_values():
    X_train, X_test, y_train, y_test = load_data("data/ai4i2020.csv")
    assert X_train.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0
    assert y_train.isna().sum() == 0
    assert y_test.isna().sum() == 0


def test_predictions_length_and_binary_values():
    X_train, X_test, y_train, y_test = load_data("data/ai4i2020.csv")
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)

    assert len(preds) == len(X_test)
    assert set(np.unique(preds).tolist()).issubset({0, 1})


def test_f1_score_threshold():
    X_train, X_test, y_train, y_test = load_data("data/ai4i2020.csv")
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    score = f1_score(y_test, preds)

    assert score >= 0.70, f"F1 score {score:.4f} is below 0.70"
