"""Exact cosine search for normalized image embeddings."""

import torch
from torch.nn.functional import normalize


def nearest(embeddings, query, k, *, exclude=None):
    if embeddings.ndim != 2 or query.ndim != 1 or embeddings.shape[1] != query.shape[0]:
        raise ValueError("expected an embedding matrix and a matching query vector")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if not torch.isfinite(embeddings).all() or not torch.isfinite(query).all():
        raise ValueError("embeddings must be finite")
    if (embeddings.norm(dim=1) == 0).any() or query.norm() == 0:
        raise ValueError("cosine search requires nonzero vectors")
    if exclude is not None and (type(exclude) is not int or not 0 <= exclude < embeddings.shape[0]):
        raise ValueError("excluded index is outside the gallery")
    scores = normalize(embeddings, dim=1) @ normalize(query, dim=0)
    order = torch.argsort(scores, descending=True, stable=True).tolist()
    return [(index, float(scores[index])) for index in order if index != exclude][:k]
