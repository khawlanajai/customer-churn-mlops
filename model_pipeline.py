import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


def prepare_data(data_path):
    """
    Charger et préparer les données Customer Churn.
    """

    # Charger le dataset
    df = pd.read_csv(data_path)

    # Transformer la colonne Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Supprimer les colonnes inutiles
    columns_to_drop = ["Surname", "Geography"]
    df = df.drop(columns_to_drop, axis=1)

    # Séparer les variables X et y
    x = df.drop(["Exited"], axis=1)
    y = df["Exited"]

    # Supprimer RowNumber et CustomerId
    x = x.drop(columns=["RowNumber", "CustomerId"])

    # Diviser les données en entraînement et test
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )

    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train):
    """
    Entraîner le modèle Random Forest.
    """

    # Créer le modèle
    rf = RandomForestClassifier(n_estimators=100, random_state=42)

    # Entraîner le modèle
    rf.fit(x_train, y_train)

    return rf


def evaluate_model(model, x_test, y_test):
    """
    Évaluer les performances du modèle.
    """

    # Faire les prédictions
    y_pred = model.predict(x_test)

    # Calculer l'accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy score:", accuracy * 100)

    # Afficher le rapport de classification
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Calculer la matrice de confusion
    matrix = confusion_matrix(y_test, y_pred)

    print("Confusion Matrix:")
    print(matrix)

    return accuracy


def save_model(model, model_path):
    """
    Sauvegarder le modèle entraîné avec Joblib.
    """

    joblib.dump(model, model_path)

    print("Model saved successfully!")


def load_model(model_path):
    """
    Charger un modèle sauvegardé.
    """

    model = joblib.load(model_path)

    print("Model loaded successfully!")

    return model
