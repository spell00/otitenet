"""Differentiable Matching Networks objective."""
import torch
import torch.nn.functional as F

def attention_logits(query, support, temperature=0.1, metric="cosine"):
    if query.ndim != 2 or support.ndim != 2 or query.shape[1] != support.shape[1]:
        raise ValueError("query/support embeddings must be compatible 2D tensors")
    if temperature <= 0: raise ValueError("temperature must be positive")
    if metric == "cosine":
        return F.normalize(query, dim=1) @ F.normalize(support, dim=1).T / temperature
    if metric == "euclidean":
        return -torch.cdist(query, support).square() / temperature
    raise ValueError(f"unsupported metric: {metric}")

def class_probabilities(query, support, support_labels, classes, temperature=0.1, metric="cosine"):
    if support.shape[0] == 0:
        raise ValueError('Matching support must not be empty')
    labels = torch.as_tensor(support_labels, device=support.device)
    classes = torch.as_tensor(classes, device=support.device)
    if not torch.all((classes[:,None] == labels[None,:]).any(dim=1)):
        raise ValueError('Matching support is missing a class')
    weights = torch.softmax(attention_logits(query, support, temperature, metric), dim=1)
    return weights @ (labels[:, None] == classes[None, :]).to(weights.dtype)

def matching_nll(query, query_labels, support, support_labels, classes, temperature=0.1, metric="cosine"):
    classes = torch.as_tensor(classes, device=query.device)
    y = torch.as_tensor(query_labels, device=query.device)
    probs = class_probabilities(query, support, support_labels, classes, temperature, metric)
    mask = y[:, None] == classes[None, :]
    if not torch.all(mask.any(dim=1)): raise ValueError("query label absent from support classes")
    return -torch.log((probs * mask.to(probs.dtype)).sum(1).clamp_min(1e-8)).mean()


def episodic_matching_loss(embeddings, labels, names=None, temperature=0.1, metric='cosine'):
    """Differentiable episodes from training-only batches; identities never cross roles.

    One randomly chosen distinct image per present class forms support. Remaining
    distinct images form queries. Repeated weighted-sampler views of a support
    identity cannot become queries. Degenerate batches have no episodic update.
    """
    labels = labels.long().reshape(-1)
    names = list(map(str, names)) if names is not None else list(map(str, range(len(labels))))
    unique = {}
    for i, name in enumerate(names):
        unique.setdefault(name, i)
    indices = list(unique.values())
    support = []
    for label in labels[indices].unique():
        candidates = [i for i in indices if labels[i] == label]
        support.append(candidates[int(torch.randint(len(candidates), ()).item())])
    support_ids = {names[i] for i in support}
    queries = [i for i in indices if names[i] not in support_ids]
    if len(support) < 2 or not queries:
        return embeddings.sum() * 0.0
    return matching_nll(embeddings[queries], labels[queries], embeddings[support], labels[support],
                        labels[support].unique(), temperature, metric)
