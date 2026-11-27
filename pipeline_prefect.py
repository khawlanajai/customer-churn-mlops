import argparse
import subprocess  # nosec B404
import sys

from pathlib import Path

from prefect import task, flow

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Churn_Modelling.csv"

MODEL_PATH = BASE_DIR / "classifier.joblib"

CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


@task
def install_dependencies():
    """
    Installer les dépendances du projet.
    """

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(BASE_DIR / "requirements.txt"),
        ],
        check=True,
        cwd=BASE_DIR,
    )

    print("Dependencies installed successfully")


@task
def prepare_data_task(data_path):
    """
    Préparer les données du projet Customer Churn.
    """

    x_train, x_test, y_train, y_test = prepare_data(data_path)

    print("Data preparation completed")

    return x_train, x_test, y_train, y_test


@task
def train_model_task(x_train, y_train):
    """
    Entraîner le modèle Random Forest.
    """

    model = train_model(x_train, y_train)

    print("Model training completed")

    return model


@task
def save_model_task(model, model_path):
    """
    Sauvegarder le modèle entraîné.
    """

    save_model(model, model_path)

    print("Model saved successfully")


@task
def load_model_task(model_path):
    """
    Charger un modèle sauvegardé.
    """

    model = load_model(model_path)

    print("Model loaded successfully")

    return model


@task
def evaluate_model_task(model, x_test, y_test):
    """
    Évaluer les performances du modèle.
    """

    accuracy = evaluate_model(model, x_test, y_test)

    print("Model evaluation completed")

    return accuracy


@task
def format_code():
    """
    Formater les fichiers Python avec Black.
    """

    subprocess.run(  # nosec B603
        [sys.executable, "-m", "black"] + CODE_FILES, check=True, cwd=BASE_DIR
    )

    print("Code formatting completed")


@task
def check_code_quality():
    """
    Vérifier la qualité du code avec Flake8.
    """

    subprocess.run(  # nosec B603
        [sys.executable, "-m", "flake8", "--max-line-length=88"] + CODE_FILES,
        check=True,
        cwd=BASE_DIR,
    )

    print("Code quality check completed")


@task
def check_code_security():
    """
    Vérifier la sécurité du code avec Bandit.
    """

    subprocess.run(  # nosec B603
        [sys.executable, "-m", "bandit", "-q"] + CODE_FILES, check=True, cwd=BASE_DIR
    )

    print("Code security check completed")


@task
def run_unit_tests():
    """
    Exécuter les tests unitaires avec Pytest.
    """

    subprocess.run(  # nosec B603
        [sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"],
        check=True,
        cwd=BASE_DIR,
    )

    print("Unit tests completed")


@flow(name="code")
def code_flow():

    install_dependencies()

    format_code()

    check_code_quality()

    check_code_security()

    run_unit_tests()

    print("Code flow completed")


@flow(name="all")
def all_flow(data_path=DATA_PATH, model_path=MODEL_PATH):

    # Vérification du code
    code_flow()

    # Préparation des données
    x_train, x_test, y_train, y_test = prepare_data_task(str(data_path))

    # Entraînement du modèle
    model = train_model_task(x_train, y_train)

    # Sauvegarde du modèle
    save_model_task(model, str(model_path))

    # Evaluation du modèle
    accuracy = evaluate_model_task(model, x_test, y_test)

    print("All flow completed")

    return accuracy


@flow(name="train")
def train_flow(data_path=DATA_PATH):

    # Préparer les données
    x_train, x_test, y_train, y_test = prepare_data_task(str(data_path))

    # Entraîner le modèle
    model = train_model_task(x_train, y_train)

    print("Train flow completed")

    return model


@flow(name="evaluate")
def evaluate_flow(data_path=DATA_PATH, model_path=MODEL_PATH):

    # Préparer les données de test
    x_train, x_test, y_train, y_test = prepare_data_task(str(data_path))

    # Charger le modèle sauvegardé
    model = load_model_task(str(model_path))

    # Evaluer le modèle
    accuracy = evaluate_model_task(model, x_test, y_test)

    print("Evaluate flow completed")

    return accuracy


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Customer Churn Prefect Pipeline")

    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "evaluate", "code"],
        default="all",
    )

    parser.add_argument("--data", default=str(DATA_PATH))

    parser.add_argument("--model", default=str(MODEL_PATH))

    args = parser.parse_args()

    if args.flow == "all":

        all_flow(args.data, args.model)

    elif args.flow in ["train", "entrainement"]:

        train_flow(args.data)

    elif args.flow == "evaluate":

        evaluate_flow(args.data, args.model)

    elif args.flow == "code":

        code_flow()
