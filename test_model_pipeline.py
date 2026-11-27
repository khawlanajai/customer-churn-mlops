
import numpy as np

from sklearn.datasets import make_classification

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model
)


def test_prepare_data():
    """
    Tester la préparation du dataset.
    """

    x_train, x_test, y_train, y_test = prepare_data(
        "data/Churn_Modelling.csv"
    )

    assert len(x_train) == 8000
    assert len(x_test) == 2000

    assert len(y_train) == 8000
    assert len(y_test) == 2000


def test_train_model():
    """
    Tester l'entraînement du modèle.
    """

    x, y = make_classification(
        n_samples=100,
        n_features=9,
        random_state=42
    )

    model = train_model(x, y)

    predictions = model.predict(x)

    assert len(predictions) == 100


def test_save_and_load_model(tmp_path):
    """
    Tester la sauvegarde et le chargement.
    """

    x, y = make_classification(
        n_samples=100,
        n_features=9,
        random_state=42
    )

    model = train_model(x, y)

    model_path = tmp_path / "test_model.joblib"

    save_model(model, model_path)

    loaded_model = load_model(model_path)

    assert loaded_model is not None

    assert np.array_equal(
        model.predict(x),
        loaded_model.predict(x)
    )
