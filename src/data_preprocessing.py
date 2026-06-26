# src/data_preprocessing.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_data(file_path):
    """
    Load dataset from CSV file.
    """

    df = pd.read_csv(file_path)

    return df


def preprocess_data(df):
    """
    Perform preprocessing steps.
    """

    # Remove Id column
    df = df.drop("Id", axis=1)

    # Encode Species column
    label_encoder = LabelEncoder()

    df["Species"] = label_encoder.fit_transform(df["Species"])

    return df, label_encoder


def split_data(df):
    """
    Split dataset into train and test sets.
    """

    X = df.drop("Species", axis=1)

    y = df["Species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def prepare_data(file_path):
    """
    Complete preprocessing pipeline.
    """

    df = load_data(file_path)

    df, label_encoder = preprocess_data(df)

    X_train, X_test, y_train, y_test = split_data(df)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        label_encoder
    )