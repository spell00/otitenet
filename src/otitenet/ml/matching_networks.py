"""Parameter-free Matching Networks inference over a labelled support set."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np


def matching_negative_log_likelihood(probabilities, labels, *, classes=None, epsilon=1e-12):
    """Return the Matching Networks query NLL from class probabilities.

    This is the negative form of Equation (2) in Vinyals et al. (2016):
    maximize the log probability of every query label conditioned on support S.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels).reshape(-1)
    if probabilities.ndim != 2:
        raise ValueError(f"Expected 2D class probabilities, got {probabilities.shape}")
    if probabilities.shape[0] != labels.shape[0]:
        raise ValueError("Matching probabilities and query labels must align")
    if probabilities.shape[0] == 0:
        raise ValueError("Matching NLL requires at least one query")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Matching probabilities must be finite and non-negative")

    class_values = np.arange(probabilities.shape[1]) if classes is None else np.asarray(classes).reshape(-1)
    if class_values.shape[0] != probabilities.shape[1]:
        raise ValueError("Matching probability columns must align with classes")
    class_to_column = {
        value.item() if hasattr(value, "item") else value: index
        for index, value in enumerate(class_values)
    }
    try:
        columns = np.asarray([
            class_to_column[value.item() if hasattr(value, "item") else value]
            for value in labels
        ], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Query label absent from Matching Networks classes: {exc.args[0]!r}") from exc

    true_probabilities = probabilities[np.arange(labels.shape[0]), columns]
    return float(-np.log(np.clip(true_probabilities, float(epsilon), 1.0)).mean())


def prepare_matching_support(
    embeddings,
    labels,
    domains,
    names,
    *,
    support_domain: str = "inference",
):
    """Select only allowed support rows and average augmented views per sample."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels = np.asarray(labels).reshape(-1)
    domains = np.asarray(domains, dtype=object).reshape(-1)
    names = np.asarray(names, dtype=object).reshape(-1)
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D support embeddings, got {embeddings.shape}")
    n = embeddings.shape[0]
    if any(len(values) != n for values in (labels, domains, names)):
        raise ValueError("Support embeddings, labels, domains, and names must align")

    wanted = str(support_domain).strip().casefold()
    mask = np.asarray([str(value).strip().casefold() == wanted for value in domains])
    if not mask.any():
        raise ValueError(f"No matching-network support samples found for domain={support_domain!r}")

    grouped = OrderedDict()
    for embedding, label, name in zip(embeddings[mask], labels[mask], names[mask]):
        key = str(name)
        entry = grouped.setdefault(key, {"embeddings": [], "label": label})
        if entry["label"] != label:
            raise ValueError(f"Support sample {key!r} has inconsistent labels")
        entry["embeddings"].append(embedding)

    support_embeddings = np.stack(
        [np.mean(entry["embeddings"], axis=0) for entry in grouped.values()]
    ).astype(np.float32, copy=False)
    support_labels = np.asarray([entry["label"] for entry in grouped.values()])
    support_names = np.asarray(list(grouped), dtype=object)
    return support_embeddings, support_labels, support_names


class MatchingAttentionClassifier:
    """Classify queries by soft attention over support embeddings.

    No classifier is fitted. Each class probability is the sum of attention
    weights assigned to support examples carrying that class label.
    """

    def __init__(
        self,
        support_embeddings,
        support_labels,
        *,
        classes=None,
        temperature: float = 0.1,
        metric: str = "cosine",
    ):
        self.support_embeddings = np.asarray(support_embeddings, dtype=np.float32)
        self.support_labels = np.asarray(support_labels).reshape(-1)
        if self.support_embeddings.ndim != 2 or self.support_embeddings.shape[0] == 0:
            raise ValueError("Matching Networks require a non-empty 2D support set")
        if self.support_embeddings.shape[0] != self.support_labels.shape[0]:
            raise ValueError("Support embeddings and labels must align")
        self.temperature = float(temperature)
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Matching Networks temperature must be positive")
        self.metric = str(metric).strip().lower()
        if self.metric not in {"cosine", "euclidean"}:
            raise ValueError(f"Unsupported matching metric: {metric!r}")
        self.classes_ = np.asarray(
            np.unique(self.support_labels) if classes is None else classes
        )
        if self.classes_.size == 0:
            raise ValueError("Matching Networks require at least one class")
        self._class_index = {value.item() if hasattr(value, "item") else value: i
                             for i, value in enumerate(self.classes_)}
        unknown = [value for value in np.unique(self.support_labels)
                   if (value.item() if hasattr(value, "item") else value) not in self._class_index]
        if unknown:
            raise ValueError(f"Support labels absent from classes: {unknown}")

    @staticmethod
    def _normalize(values):
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / np.maximum(norms, 1e-12)

    def _attention(self, queries):
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        if queries.ndim != 2 or queries.shape[1] != self.support_embeddings.shape[1]:
            raise ValueError(
                f"Query shape {queries.shape} does not match support dimension "
                f"{self.support_embeddings.shape[1]}"
            )
        if self.metric == "cosine":
            logits = self._normalize(queries) @ self._normalize(self.support_embeddings).T
        else:
            delta = queries[:, None, :] - self.support_embeddings[None, :, :]
            logits = -np.sum(delta * delta, axis=2)
        logits = logits / self.temperature
        logits = logits - np.max(logits, axis=1, keepdims=True)
        weights = np.exp(logits)
        return weights / np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-12)

    def predict_proba(self, queries):
        attention = self._attention(queries)
        probabilities = np.zeros(
            (attention.shape[0], self.classes_.shape[0]), dtype=np.float32
        )
        for support_index, label in enumerate(self.support_labels):
            key = label.item() if hasattr(label, "item") else label
            probabilities[:, self._class_index[key]] += attention[:, support_index]
        return probabilities

    def predict(self, queries):
        return self.classes_[np.argmax(self.predict_proba(queries), axis=1)]
