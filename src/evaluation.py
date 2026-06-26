# src/evaluation.py

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)


def get_best_model(results, trained_models):
    """
    Select best model based on testing accuracy.
    """

    best_model_name = None
    best_accuracy = 0

    for model_name, scores in results.items():

        if scores["Testing Accuracy"] > best_accuracy:

            best_accuracy = scores["Testing Accuracy"]

            best_model_name = model_name

    best_model = trained_models[best_model_name]

    print("\n" + "=" * 50)
    print("BEST MODEL")
    print("=" * 50)

    print(f"\nModel Name : {best_model_name}")
    print(f"Accuracy   : {best_accuracy:.4f}")

    return best_model_name, best_model


def evaluate_model(
    model,
    X_test,
    y_test,
    label_encoder
):
    """
    Generate classification report and confusion matrix.
    """

    predictions = model.predict(X_test)

    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)

    report = classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_
    )

    print(report)

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        predictions
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig(
        "outputs/plots/confusion_matrix.png",
        bbox_inches="tight"
    )

    plt.show()


def plot_model_comparison(results):
    """
    Plot model comparison graph.
    """

    model_names = []
    accuracies = []

    for model_name, scores in results.items():

        model_names.append(model_name)

        accuracies.append(
            scores["Testing Accuracy"]
        )

    plt.figure(figsize=(8, 5))

    plt.bar(
        model_names,
        accuracies
    )

    plt.title("Model Accuracy Comparison")
    plt.xlabel("Models")
    plt.ylabel("Testing Accuracy")

    plt.ylim(0.80, 1.05)

    plt.savefig(
        "outputs/plots/model_comparison.png",
        bbox_inches="tight"
    )

    plt.show()


def save_model(model, label_encoder):
    """
    Save trained model and encoder.
    """

    import joblib

    joblib.dump(
        model,
        "models/iris_model.pkl"
    )

    joblib.dump(
        label_encoder,
        "models/label_encoder.pkl"
    )

    print("\nModel and Encoder saved successfully.")