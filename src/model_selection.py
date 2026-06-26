# src/model_selection.py

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt


def find_best_k(X_train, X_test, y_train, y_test):
    """
    Find the optimal K value for KNN.
    """

    k_values = range(1, 16)

    scores = []

    best_score = 0
    best_k = 1

    for k in k_values:

        model = KNeighborsClassifier(n_neighbors=k)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        score = accuracy_score(y_test, predictions)

        scores.append(score)

        if score > best_score:
            best_score = score
            best_k = k

    plt.figure(figsize=(8, 5))

    plt.plot(
        k_values,
        scores,
        marker="o"
    )

    plt.title("KNN Hyperparameter Tuning")
    plt.xlabel("K Value")
    plt.ylabel("Accuracy")
    plt.grid(True)

    plt.savefig(
        "outputs/plots/knn_hyperparameter_tuning.png",
        bbox_inches="tight"
    )

    plt.show()

    print(f"\nBest K Value : {best_k}")
    print(f"Best Accuracy: {best_score:.4f}")

    return best_k