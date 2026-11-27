import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():

    # Créer un analyseur des arguments CLI
    parser = argparse.ArgumentParser(description="Customer Churn ML Pipeline")

    parser.add_argument(
        "--action",
        choices=["all", "train", "evaluate"],
        default="all",
        help="Action to execute",
    )

    parser.add_argument(
        "--data", default="data/Churn_Modelling.csv", help="Dataset path"
    )

    parser.add_argument("--model", default="classifier.joblib", help="Model file path")

    args = parser.parse_args()

    # Préparer les données
    x_train, x_test, y_train, y_test = prepare_data(args.data)

    if args.action == "all" or args.action == "train":

        # Entraîner le modèle
        model = train_model(x_train, y_train)

        # Sauvegarder le modèle
        save_model(model, args.model)

        # Évaluer le modèle si action = all
        if args.action == "all":
            evaluate_model(model, x_test, y_test)

    elif args.action == "evaluate":

        # Charger le modèle sauvegardé
        model = load_model(args.model)

        # Évaluer le modèle
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
