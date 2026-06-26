from src.data_preprocessing import prepare_data
from src.model_selection import find_best_k
from src.model_training import train_models

from src.evaluation import (
    get_best_model,
    evaluate_model,
    plot_model_comparison,
    save_model
)

file_path = "data/Iris.csv"

# Data Preprocessing
X_train, X_test, y_train, y_test, encoder = prepare_data(file_path)

# Hyperparameter Tuning
print("\n" + "=" * 50)
print("KNN HYPERPARAMETER TUNING")
print("=" * 50)

best_k = find_best_k(
    X_train,
    X_test,
    y_train,
    y_test
)

# Model Training
results, trained_models = train_models(
    X_train,
    X_test,
    y_train,
    y_test,
    best_k
)

# Best Model Selection
best_model_name, best_model = get_best_model(
    results,
    trained_models
)

# Evaluation
evaluate_model(
    best_model,
    X_test,
    y_test,
    encoder
)

# Comparison Graph
plot_model_comparison(results)

# Save Best Model
save_model(
    best_model,
    encoder
)