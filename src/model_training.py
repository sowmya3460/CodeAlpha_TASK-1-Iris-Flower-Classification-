# src/model_training.py

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def train_models(
    X_train,
    X_test,
    y_train,
    y_test,
    best_k
):
    """
    Train multiple machine learning models
    and compare performance.
    """

    models = {
        "Logistic Regression": LogisticRegression(max_iter=200),

        "KNN": KNeighborsClassifier(
            n_neighbors=best_k
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    results = {}
    trained_models = {}

    print("\n" + "=" * 50)
    print("MODEL TRAINING RESULTS")
    print("=" * 50)

    for name, model in models.items():

        model.fit(X_train, y_train)

        train_accuracy = model.score(
            X_train,
            y_train
        )

        test_accuracy = model.score(
            X_test,
            y_test
        )

        print(f"\n{name}")
        print("-" * len(name))
        print(
            f"Training Accuracy : {train_accuracy:.4f}"
        )
        print(
            f"Testing Accuracy  : {test_accuracy:.4f}"
        )

        results[name] = {
            "Training Accuracy": train_accuracy,
            "Testing Accuracy": test_accuracy
        }

        trained_models[name] = model

    return results, trained_models