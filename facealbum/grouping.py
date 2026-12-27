"""Decide which faces belong to the same person, from unit-length embeddings."""
from __future__ import annotations

import numpy as np

CHUNK = 2048


def match_people(faces, known, owners, threshold, rejected) -> list:
    """Best known person per face, or None.

    A person's similarity is the mean of their 3 closest faces, so one odd photo
    cannot pull strangers in.
    """
    result = [None] * len(faces)
    if not len(faces) or not len(known):
        return result
    owners = np.asarray(owners)
    people = np.unique(owners)
    for start in range(0, len(faces), CHUNK):
        sims = faces[start:start + CHUNK] @ known.T
        table = np.empty((len(sims), len(people)), np.float32)
        for j, p in enumerate(people):
            s = sims[:, owners == p]
            k = min(3, s.shape[1])
            table[:, j] = np.partition(s, s.shape[1] - k, axis=1)[:, -k:].mean(axis=1)
        for i, row in enumerate(table):
            for j in np.argsort(-row):
                if row[j] < threshold:
                    break
                if people[j] not in rejected[start + i]:
                    result[start + i] = int(people[j])
                    break
    return result


def cluster(vecs, threshold, neighbours=40, rounds=20, seed=0) -> list[list[int]]:
    """Chinese-whispers clustering on the nearest-neighbour graph, then merging of
    groups whose average similarity passes the threshold. The number of people does
    not need to be known. Results are repeatable."""
    n = len(vecs)
    if n == 0:
        return []
    edges = []
    for start in range(0, n, CHUNK):
        sims = vecs[start:start + CHUNK] @ vecs.T
        for i, row in enumerate(sims):
            row[start + i] = -1
            idx = np.flatnonzero(row >= threshold)
            if len(idx) > neighbours:
                idx = idx[np.argpartition(-row[idx], neighbours)[:neighbours]]
            edges.append((idx, row[idx].copy()))

    labels = np.arange(n)
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        changed = False
        for i in rng.permutation(n):
            idx, w = edges[i]
            if not len(idx):
                continue
            names, inverse = np.unique(labels[idx], return_inverse=True)
            best = names[np.argmax(np.bincount(inverse, weights=w))]
            if best != labels[i]:
                labels[i], changed = best, True
        if not changed:
            break

    groups = [np.flatnonzero(labels == l) for l in np.unique(labels)]
    # The dot product of two groups' mean vectors is their average pairwise similarity.
    sums = np.array([vecs[g].sum(axis=0) for g in groups])
    sizes = np.array([len(g) for g in groups], np.float32)
    members = [list(map(int, g)) for g in groups]
    multi = [i for i in range(len(groups)) if sizes[i] > 1]
    while len(multi) > 1:
        means = sums[multi] / sizes[multi, None]
        sim = means @ means.T
        np.fill_diagonal(sim, -1)
        a, b = divmod(int(sim.argmax()), len(multi))
        if sim[a, b] < threshold:
            break
        i, j = multi[a], multi[b]
        sums[i] += sums[j]
        sizes[i] += sizes[j]
        members[i] += members[j]
        members[j] = []
        multi.pop(b)
    return sorted((sorted(m) for m in members if m), key=lambda m: (-len(m), m[0]))
