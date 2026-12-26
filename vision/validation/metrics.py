"""Scoring. Plain numpy, so it can be tested against hand-worked answers."""
from collections import defaultdict

import numpy as np


def normalize(x):
    x = np.asarray(x, float)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def prototypes(embeddings, labels):
    """One averaged embedding per part, as src/build_reference_db.py does it."""
    labels = np.asarray(labels)
    names = sorted(set(labels.tolist()))
    return names, normalize([np.asarray(embeddings)[labels == n].mean(0) for n in names])


def rank(queries, names, protos):
    """Names ordered best first, and the cosine similarities, for each query."""
    sims = normalize(queries) @ normalize(protos).T
    order = np.argsort(-sims, axis=1, kind="stable")
    return [[names[j] for j in row] for row in order], np.take_along_axis(sims, order, 1)


def retrieval_report(queries, truth, names, protos):
    ranked, sims = rank(queries, names, protos)
    hits = np.array([r[0] == t for r, t in zip(ranked, truth)])
    recall, confusion = defaultdict(list), defaultdict(int)
    for r, t, hit in zip(ranked, truth, hits):
        recall[t].append(hit)
        if not hit:
            confusion[(t, r[0])] += 1
    per_part = {k: float(np.mean(v)) for k, v in sorted(recall.items())}
    return {
        "queries": len(truth),
        "parts": len(names),
        "chance": 1 / len(names),
        "top1": float(hits.mean()),
        "top3": float(np.mean([t in r[:3] for r, t in zip(ranked, truth)])),
        "worst_part_recall": min(per_part.values()),
        "per_part_recall": per_part,
        "confusions": [{"actual": a, "predicted": b, "count": n}
                       for (a, b), n in sorted(confusion.items(), key=lambda kv: -kv[1])[:10]],
        "mean_margin": float(np.mean(sims[:, 0] - sims[:, 1])) if len(names) > 1 else None,
    }


def wilson(successes, total, z=1.96):
    """95% confidence interval for a proportion."""
    if total == 0:
        return 0.0, 1.0
    p, d = successes / total, 1 + z * z / total
    mid = (p + z * z / (2 * total)) / d
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return float(max(mid - half, 0)), float(min(mid + half, 1))


def event_report(events, threshold):
    """Summarise what the engine did for each brick shown to it.

    Each event: {"truth": part id, or None if the part is not in the database,
                 "predictions": [(part, confidence), ...]}
    """
    known = [e for e in events if e["truth"] is not None]
    unknown = [e for e in events if e["truth"] is None]
    seen = [e for e in known if e["predictions"]]
    right = [e for e in known if e["predictions"] and e["predictions"][0][0] == e["truth"]]
    accepted = [e for e in seen if e["predictions"][0][1] >= threshold]
    accepted_right = [e for e in accepted if e["predictions"][0][0] == e["truth"]]
    false_accept = [e for e in unknown if e["predictions"] and e["predictions"][0][1] >= threshold]

    def share(part, whole):
        return len(part) / len(whole) if whole else None

    return {
        "bricks": len(known),
        "classified": share(seen, known),
        "counted_once": share([e for e in known if len(e["predictions"]) == 1], known),
        "double_counted": share([e for e in known if len(e["predictions"]) > 1], known),
        "accuracy": share(right, known),
        "accuracy_ci95": wilson(len(right), len(known)),
        "accepted": share(accepted, known),
        "accuracy_when_accepted": share(accepted_right, accepted),
        "unknown_bricks": len(unknown),
        "unknown_accepted": share(false_accept, unknown),
    }
