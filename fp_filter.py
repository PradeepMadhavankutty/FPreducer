import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sentence_transformers import SentenceTransformer  

class FPReducer:
    def __init__(self, method="centroid", threshold=0.7, n_components=3):
        self.method = method
        self.threshold = threshold
        self.tp_centroid = None
        self.gmm = None
        self.n_components = n_components

    def fit(self, tp_embeddings):
        if self.method == "centroid":
            self.tp_centroid = np.mean(tp_embeddings, axis=0).reshape(1, -1)
        elif self.method == "gmm":
            self.gmm = GaussianMixture(n_components=self.n_components, covariance_type="full", random_state=42)
            self.gmm.fit(tp_embeddings)

    def score(self, pred_embeddings):
        if self.method == "centroid":
            return cosine_similarity(pred_embeddings, self.tp_centroid).flatten()
        elif self.method == "gmm":
            return self.gmm.score_samples(pred_embeddings)

    def filter(self, pred_embeddings, pred_confidences=None, alpha=0.5):
        scores = self.score(pred_embeddings)
        scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

        if pred_confidences is not None:
            final_scores = alpha * pred_confidences + (1 - alpha) * scores_norm
        else:
            final_scores = scores_norm

        keep_mask = final_scores >= self.threshold
        return keep_mask, final_scores


def build_reference_space(csv_path, model_name="all-MiniLM-L6-v2"):
    df = pd.read_csv(csv_path)
    df["text"] = df["Entity Name"].astype(str) + " | " + df["Value"].astype(str)

    model = SentenceTransformer(model_name)
    embeddings = model.encode(df["text"].tolist(), convert_to_numpy=True)

    return df, embeddings, model


def evaluate_predictions(pred_csv, reference_embeddings, model, method="centroid", threshold=0.7):
    pred_df = pd.read_csv(pred_csv)
    pred_df["text"] = pred_df["Entity Name"].astype(str) + " | " + pred_df["Value"].astype(str)

    pred_embeddings = model.encode(pred_df["text"].tolist(), convert_to_numpy=True)

    reducer = FPReducer(method=method, threshold=threshold)
    reducer.fit(reference_embeddings)

    confidences = pred_df["Confidence"].values if "Confidence" in pred_df else None
    keep_mask, scores = reducer.filter(pred_embeddings, confidences)

    pred_df["SimilarityScore"] = scores
    pred_df["Decision"] = np.where(keep_mask, "Retain", "Reject")

    return pred_df
