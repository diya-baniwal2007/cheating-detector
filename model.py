from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
import random

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocess import clean_text
from utils import build_pair_label, risk_band


BASE_SYNTHETIC_TEXTS = [
    "Machine learning models learn patterns from historical student outcomes and can support early intervention in schools.",
    "Renewable energy adoption reduces carbon emissions and improves long term environmental sustainability for cities.",
    "Cloud computing enables organizations to scale infrastructure quickly while controlling operational costs.",
    "Cybersecurity awareness training helps employees identify phishing attempts and protect institutional data.",
    "Data visualization turns raw metrics into dashboards that decision makers can interpret rapidly.",
    "Natural language processing supports sentiment analysis, document classification, and conversational systems.",
    "Economic inflation influences purchasing power, wages, and consumer confidence across industries.",
    "Robotics in healthcare improves surgical precision, automates logistics, and enhances patient monitoring.",
    "Blockchain technology provides transparent record keeping and can strengthen supply chain traceability.",
    "Remote learning platforms increase accessibility but require careful design to preserve engagement and equity.",
]

RANDOM_SEED = 42


@dataclass
class ModelBundle:
    trained_models: dict
    metrics_frame: pd.DataFrame
    feature_names: list[str]


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def build_document_features(processed_assignments: list[dict]) -> dict:
    labels = [item["label"] for item in processed_assignments]
    cleaned_texts = [item["clean_text"] or "empty_submission" for item in processed_assignments]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(cleaned_texts)
    similarity_matrix = cosine_similarity(tfidf_matrix)

    feature_rows = []
    for item in processed_assignments:
        tokens = item["tokens"]
        unique_tokens = len(set(tokens))
        feature_rows.append(
            {
                "label": item["label"],
                "text_length": len(item["original_text"]),
                "token_count": len(tokens),
                "unique_ratio": _safe_ratio(unique_tokens, max(len(tokens), 1)),
            }
        )

    feature_frame = pd.DataFrame(feature_rows)
    dense_matrix = tfidf_matrix.toarray()

    if dense_matrix.shape[1] >= 2 and len(processed_assignments) >= 2:
        component_count = 2 if min(dense_matrix.shape[0], dense_matrix.shape[1]) >= 2 else 1
        pca = PCA(n_components=component_count, random_state=RANDOM_SEED)
        reduced = pca.fit_transform(dense_matrix)
        if component_count == 1:
            reduced = np.column_stack([reduced[:, 0], np.zeros(len(processed_assignments))])
    else:
        reduced = np.column_stack([np.arange(len(processed_assignments)), np.zeros(len(processed_assignments))])

    return {
        "labels": labels,
        "tfidf_matrix": tfidf_matrix,
        "similarity_matrix": similarity_matrix,
        "feature_frame": feature_frame,
        "reduced_points": reduced,
        "vectorizer": vectorizer,
    }


def _near_duplicate_variant(text: str, rng: random.Random) -> str:
    tokens = text.split()
    if len(tokens) <= 4:
        return text

    retained = [token for token in tokens if rng.random() > 0.18]
    retained = retained or tokens[:]
    retained.extend(rng.sample(["analysis", "evidence", "student", "assignment"], k=2))
    return " ".join(retained[: len(tokens) + 2])


def _excerpt_variant(text: str) -> str:
    tokens = text.split()
    if len(tokens) <= 6:
        return text
    midpoint = max(4, len(tokens) // 2)
    return " ".join(tokens[: midpoint + 2])


def pair_feature_vector(left_text: str, right_text: str) -> dict:
    left_clean = clean_text(left_text)
    right_clean = clean_text(right_text)
    left_tokens = left_clean.split()
    right_tokens = right_clean.split()
    left_set = set(left_tokens)
    right_set = set(right_tokens)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([left_clean or "empty_submission", right_clean or "empty_submission"])
    cosine_score = float(cosine_similarity(matrix)[0, 1])

    overlap = sorted(left_set & right_set)
    return {
        "cosine_similarity": cosine_score,
        "word_overlap_ratio": _safe_ratio(len(overlap), len(left_set | right_set)),
        "common_word_count": float(len(overlap)),
        "length_ratio": _safe_ratio(min(len(left_tokens), len(right_tokens)), max(len(left_tokens), len(right_tokens), 1)),
        "char_length_gap": float(abs(len(left_text) - len(right_text))),
    }


def build_training_dataset(seed_texts: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    rng = random.Random(RANDOM_SEED)
    cleaned_texts = []

    for text in seed_texts + BASE_SYNTHETIC_TEXTS:
        cleaned = clean_text(text)
        if cleaned and cleaned not in cleaned_texts:
            cleaned_texts.append(cleaned)

    positive_rows = []
    negative_rows = []

    for text in cleaned_texts:
        positive_rows.append(pair_feature_vector(text, _near_duplicate_variant(text, rng)))
        positive_rows.append(pair_feature_vector(text, _excerpt_variant(text)))

    all_pairs = list(combinations(cleaned_texts, 2))
    rng.shuffle(all_pairs)
    for left_text, right_text in all_pairs[: max(len(positive_rows), 20)]:
        negative_rows.append(pair_feature_vector(left_text, right_text))

    feature_frame = pd.DataFrame(positive_rows + negative_rows)
    labels = pd.Series([1] * len(positive_rows) + [0] * len(negative_rows), name="label")
    return feature_frame, labels


def train_model_bundle(seed_texts: list[str]) -> ModelBundle:
    features, labels = build_training_dataset(seed_texts)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    model_specs = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
            ]
        ),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=RANDOM_SEED),
        "Neural Network": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=900, alpha=0.001, random_state=RANDOM_SEED)),
            ]
        ),
    }

    trained_models = {}
    metric_rows = []

    for model_name, model in model_specs.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metric_rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(y_test, predictions, zero_division=0),
                "Recall": recall_score(y_test, predictions, zero_division=0),
                "F1-Score": f1_score(y_test, predictions, zero_division=0),
            }
        )
        model.fit(features, labels)
        trained_models[model_name] = model

    metrics_frame = pd.DataFrame(metric_rows)
    return ModelBundle(trained_models=trained_models, metrics_frame=metrics_frame, feature_names=list(features.columns))


def predict_risk_score(model_bundle: ModelBundle, model_name: str, pair_features: dict) -> float:
    model = model_bundle.trained_models[model_name]
    frame = pd.DataFrame([pair_features])[model_bundle.feature_names]

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(frame)[0, 1])
    elif hasattr(model, "decision_function"):
        margin = float(model.decision_function(frame)[0])
        probability = 1 / (1 + math.exp(-margin))
    else:
        probability = float(model.predict(frame)[0])

    return round(probability * 100, 2)


def cluster_assignments(reduced_points: np.ndarray) -> np.ndarray:
    sample_count = len(reduced_points)
    if sample_count == 0:
        return np.array([])
    if sample_count == 1:
        return np.array([0])

    cluster_count = min(3, sample_count)
    if sample_count <= 3:
        cluster_count = 2 if sample_count > 2 else 1

    kmeans = KMeans(n_clusters=cluster_count, random_state=RANDOM_SEED, n_init=10)
    return kmeans.fit_predict(reduced_points)


def detect_outliers(tfidf_matrix, feature_frame: pd.DataFrame) -> np.ndarray:
    dense_matrix = tfidf_matrix.toarray()
    numeric_features = feature_frame[["text_length", "token_count", "unique_ratio"]].to_numpy()
    combined = np.hstack([dense_matrix, numeric_features])

    if len(combined) < 3:
        return np.ones(len(combined), dtype=int)

    contamination = min(0.25, max(0.1, 1 / len(combined)))
    detector = IsolationForest(contamination=contamination, random_state=RANDOM_SEED, n_estimators=250)
    return detector.fit_predict(combined)


def build_pair_analysis(
    processed_assignments: list[dict],
    similarity_matrix: np.ndarray,
    model_bundle: ModelBundle,
    selected_model: str,
    threshold: float,
) -> pd.DataFrame:
    rows = []

    for left_index, right_index in combinations(range(len(processed_assignments)), 2):
        left = processed_assignments[left_index]
        right = processed_assignments[right_index]
        overlap_terms = sorted(set(left["tokens"]) & set(right["tokens"]))
        pair_features = pair_feature_vector(left["original_text"], right["original_text"])
        risk_score = predict_risk_score(model_bundle, selected_model, pair_features)
        similarity_score = float(similarity_matrix[left_index, right_index])

        reasons = []
        if similarity_score >= threshold:
            reasons.append("TF-IDF similarity crossed the review threshold.")
        if pair_features["word_overlap_ratio"] >= 0.35:
            reasons.append("Strong keyword overlap was found between the submissions.")
        if pair_features["length_ratio"] >= 0.8:
            reasons.append("Submission lengths are unusually close.")
        if not reasons:
            reasons.append("Model flags mild structural overlap but below hard similarity threshold.")

        rows.append(
            {
                "Pair": build_pair_label(left["label"], right["label"]),
                "Left": left["label"],
                "Right": right["label"],
                "Similarity": similarity_score,
                "Word Overlap": pair_features["word_overlap_ratio"],
                "Common Terms": overlap_terms[:15],
                "Risk Score": risk_score,
                "Risk Level": risk_band(risk_score),
                "Reason": " ".join(reasons),
            }
        )

    if not rows:
        return pd.DataFrame(columns=["Pair", "Left", "Right", "Similarity", "Word Overlap", "Common Terms", "Risk Score", "Risk Level", "Reason"])

    return pd.DataFrame(rows).sort_values(by=["Risk Score", "Similarity"], ascending=False).reset_index(drop=True)


def build_cluster_summary(labels: list[str], cluster_labels: np.ndarray, similarity_matrix: np.ndarray) -> pd.DataFrame:
    rows = []
    unique_clusters = sorted(set(cluster_labels.tolist())) if len(cluster_labels) else []

    for cluster_id in unique_clusters:
        member_indices = [index for index, label in enumerate(cluster_labels) if label == cluster_id]
        member_names = [labels[index] for index in member_indices]

        if len(member_indices) > 1:
            scores = [float(similarity_matrix[left_index, right_index]) for left_index, right_index in combinations(member_indices, 2)]
            average_similarity = float(np.mean(scores)) if scores else 0.0
        else:
            average_similarity = 0.0

        rows.append(
            {
                "Cluster": f"Cluster {cluster_id + 1}",
                "Members": ", ".join(member_names),
                "Group Size": len(member_names),
                "Average Similarity": round(average_similarity, 3),
            }
        )

    return pd.DataFrame(rows)
