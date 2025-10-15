import os
from typing import Tuple, List, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class DeepModelTrainer:
    """
    Deep learning-based trainer for transaction embedding, clustering, and anomaly detection.

    - Text pipeline: TextVectorization -> Embedding -> GlobalAveragePooling
    - Numeric pipeline: [amount_log, day_of_week, day_of_month, is_weekend] standardized
    - Autoencoder: learns to reconstruct numeric features from combined text+numeric representation
    - Encoder outputs latent vectors (used for clustering with KMeans)
    - Anomalies detected via reconstruction error thresholding

    Public API mirrors ModelTrainer where possible:
    - train_clustering_model(df) -> df with 'cluster'
    - detect_anomalies(df) -> df with 'is_anomaly' in {1, -1}
    - generate_budget_recommendations(df) -> list of {category, recommendation}
    - save_models(path), load_models(path)
    """

    def __init__(
        self,
        n_clusters: int = 5,
        random_state: int = 42,
        vocab_size: int = 5000,
        max_tokens: int = 5000,
        sequence_length: int = 40,
        embedding_dim: int = 64,
        latent_dim: int = 16,
        epochs: int = 10,
        batch_size: int = 32,
    ) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size

        # sklearn components
        self.cluster_model = KMeans(n_clusters=n_clusters, random_state=random_state)

        # text vectorizer
        self.text_vectorizer = layers.TextVectorization(
            max_tokens=max_tokens,
            output_mode="int",
            output_sequence_length=sequence_length,
            standardize="lower_and_strip_punctuation",
        )

        # numeric scaler params
        self._num_mean: np.ndarray | None = None
        self._num_std: np.ndarray | None = None

        # keras models
        self.encoder: keras.Model | None = None
        self.autoencoder: keras.Model | None = None

    # ---------------------------
    # Preprocessing
    # ---------------------------
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Prepare data for model: returns (df_with_features, text_tokens, numeric_scaled)"""
        df = df.copy()

        # amount log
        df["amount_log"] = np.log1p(df["amount"].abs())

        # time features
        df["day_of_week"] = df["date"].dt.dayofweek
        df["day_of_month"] = df["date"].dt.day
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

        # numeric matrix
        num = df[["amount_log", "day_of_week", "day_of_month", "is_weekend"]].astype(float).values

        # fit scaler if needed
        if self._num_mean is None or self._num_std is None:
            self._num_mean = num.mean(axis=0)
            self._num_std = num.std(axis=0) + 1e-6
        num_scaled = (num - self._num_mean) / self._num_std

        # fit text vectorizer if needed
        texts = df["description"].astype(str).values
        if self.encoder is None and self.autoencoder is None:
            # adapt only once on training corpus
            self.text_vectorizer.adapt(texts)

        text_tokens = self.text_vectorizer(texts)
        # Ensure eager tensor to numpy for sklearn compatibility where needed
        text_tokens = tf.convert_to_tensor(text_tokens)

        return df, text_tokens, num_scaled

    # ---------------------------
    # Model building
    # ---------------------------
    def _build_models(self) -> None:
        """Create encoder and autoencoder Keras models."""
        # Inputs
        text_input = keras.Input(shape=(self.sequence_length,), dtype=tf.int32, name="text")
        num_input = keras.Input(shape=(4,), dtype=tf.float32, name="num")

        # Text embedding
        x = layers.Embedding(self.max_tokens, self.embedding_dim, name="embed")(text_input)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(64, activation="relu")(x)

        # Combine with numeric
        combined = layers.Concatenate()([x, num_input])
        h = layers.Dense(64, activation="relu")(combined)
        h = layers.Dense(32, activation="relu")(h)

        # Latent
        z = layers.Dense(self.latent_dim, activation="linear", name="latent")(h)

        # Decoder to reconstruct numeric features only (4 dims)
        d = layers.Dense(32, activation="relu")(z)
        d = layers.Dense(16, activation="relu")(d)
        num_recon = layers.Dense(4, activation="linear", name="num_recon")(d)

        # Models
        self.encoder = keras.Model(inputs=[text_input, num_input], outputs=z, name="encoder")
        self.autoencoder = keras.Model(inputs=[text_input, num_input], outputs=num_recon, name="autoencoder")

        self.autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")

    # ---------------------------
    # Training and inference
    # ---------------------------
    def train_clustering_model(self, df: pd.DataFrame) -> pd.DataFrame:
        """Train deep autoencoder and KMeans on latent vectors; returns df with 'cluster'."""
        df_prep, X_text, X_num = self.preprocess_data(df)

        if self.autoencoder is None or self.encoder is None:
            self._build_models()

        # Train to reconstruct numeric features
        self.autoencoder.fit(
            x={"text": X_text, "num": X_num},
            y=X_num,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0,
        )

        # Get latent vectors
        z = self.encoder.predict({"text": X_text, "num": X_num}, verbose=0)

        # Cluster in latent space
        self.cluster_model.fit(z)
        clusters = self.cluster_model.predict(z)
        df_prep["cluster"] = clusters
        return df_prep

    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute reconstruction errors and mark anomalies as -1, normals as 1."""
        if self.autoencoder is None or self.encoder is None:
            # Train minimally if not trained yet
            _ = self.train_clustering_model(df)

        df_prep, X_text, X_num = self.preprocess_data(df)
        num_recon = self.autoencoder.predict({"text": X_text, "num": X_num}, verbose=0)
        errors = np.mean((num_recon - X_num) ** 2, axis=1)

        # Threshold: mean + 2*std
        threshold = float(errors.mean() + 2 * errors.std())
        is_anomaly = np.where(errors > threshold, -1, 1)  # mimic IsolationForest output

        df_prep["is_anomaly"] = is_anomaly
        return df_prep

    def generate_budget_recommendations(self, df: pd.DataFrame) -> List[Dict[str, float]]:
        """Same logic as classic trainer; works on categorized expense df."""
        all_expenses = df[df["transaction_type"] == "expense"]
        if all_expenses.empty or "category" not in all_expenses.columns:
            return []

        budget = all_expenses.groupby("category")["amount"].agg(["mean", "std"]).reset_index()
        budget["recommendation"] = budget.apply(
            lambda x: x["mean"] + (x["std"] * 0.5 if not pd.isna(x["std"]) else x["mean"] * 0.2),
            axis=1,
        )
        budget["recommendation"] = budget["recommendation"].fillna(50).clip(lower=10)
        return budget[["category", "recommendation"]].to_dict(orient="records")

    # ---------------------------
    # Persistence
    # ---------------------------
    def save_models(self, path: str = "models/") -> None:
        os.makedirs(path, exist_ok=True)

        # Save keras models
        if self.encoder is not None:
            self.encoder.save(os.path.join(path, "encoder.keras"))
        if self.autoencoder is not None:
            # Include text_vectorizer as a preprocessing layer wrapped in a functional model for export
            self.autoencoder.save(os.path.join(path, "autoencoder.keras"))

        # Save sklearn artifacts and scaler params
        joblib.dump(self.cluster_model, os.path.join(path, "deep_kmeans.pkl"))
        joblib.dump(
            {"mean": self._num_mean, "std": self._num_std},
            os.path.join(path, "num_scaler.pkl"),
        )

        # Save text vectorizer weights via SavedModel (as part of a simple model)
        tv_input = keras.Input(shape=(1,), dtype=tf.string)
        tv_out = self.text_vectorizer(tv_input)
        tv_model = keras.Model(tv_input, tv_out)
        tv_model.save(os.path.join(path, "text_vectorizer.keras"))

    def load_models(self, path: str = "models/") -> None:
        # Load text vectorizer model and extract layer
        tv_model = keras.models.load_model(os.path.join(path, "text_vectorizer.keras"))
        # The first layer after Input should be TextVectorization
        for layer in tv_model.layers:
            if isinstance(layer, layers.TextVectorization):
                self.text_vectorizer = layer
                break

        # Load keras models
        self.encoder = keras.models.load_model(os.path.join(path, "encoder.keras"))
        self.autoencoder = keras.models.load_model(os.path.join(path, "autoencoder.keras"))

        # sklearn artifacts
        self.cluster_model = joblib.load(os.path.join(path, "deep_kmeans.pkl"))
        scaler = joblib.load(os.path.join(path, "num_scaler.pkl"))
        self._num_mean = scaler["mean"]
        self._num_std = scaler["std"]
