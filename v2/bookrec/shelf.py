"""Stage 4: a shelf of books, scored in the browser.

The blend scores a reader as a sum over their books: each of its three models (EASE, RP3beta,
the text model) is a book-to-book table, and a reader's score for a book adds up that book's
column over the rows of the books they have. The blend then puts each reader's three sums on
one scale (z-scores over the books they could be recommended) and weighs them 0.2, 0.7, 0.1.

The demo runs one table instead, so that a shelf's score is a plain sum the browser can do:

    C[j, i] = sum over models m of  w_m * T_m[j, i] / sd_m(j)

with sd_m(j) the standard deviation of row j of T_m without its own cell (a reader of book j
alone, scaled as the blend scales them; the mean they subtract moves no rank), and 0 on the
diagonal. Each book keeps its K strongest links, each as a level of 8 bits against the row's
strongest, so a link is worth scale[j] * level. A shelf's score for a book is the sum of its
links from the shelf's books, and each shelf book's part of it is exact: that is where a
recommendation "came from".

`recommend` is the scorer the page runs, step for step, in float64, so the browser's lists equal
these to the bit; `score_readers` is the same sum for every benchmark reader, which is how the
table is scored on the held-out ratings, as the reports score every model.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

import numpy as np

from bookrec.metrics import ranking_metrics, ranking_per_user

K = 50  # links kept per book
TOP = 255  # a row's strongest link is level 255
MAX_SHELF = 12  # books a shelf may hold on the page
SECOND_SOURCE = 0.25  # a second shelf book is named when its share is at least this
MODELS = ("ease", "rp3beta", "text")


def one_table(tables: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """C: each model's rows over their standard deviation without their own cell, weighted and
    added, in the order of MODELS; 0 on the diagonal."""
    n = tables[MODELS[0]].shape[0]
    off = ~np.eye(n, dtype=bool)
    c = np.zeros((n, n))
    for name in MODELS:
        t = np.asarray(tables[name], dtype=float)
        sd = t[off].reshape(n, n - 1).std(axis=1)
        sd[sd == 0] = 1
        c += weights[name] * t / sd[:, None]
    np.fill_diagonal(c, 0)
    return c


def shortest_float32(x: float) -> float:
    """x as a float32, written at the shortest text that gives that float32 back, and read
    again as a float64: the number the page parses from shelf.json, so both sides use it."""
    return float(str(np.float32(x)))


@dataclass(frozen=True)
class ShelfTable:
    ids: np.ndarray  # books x K, uint16: each book's links, strongest first (equal: lower id first)
    levels: np.ndarray  # books x K, uint8: each link against the row's strongest, 1 to 255
    scale: np.ndarray  # books, float64: the row's strongest link, through shortest_float32
    never: list[int]  # books never recommended (they still count as a shelf's books)
    same: list[list[int]]  # groups of books that are one book: a list holds one of each

    @property
    def n_items(self) -> int:
        return len(self.scale)


def cut(c: np.ndarray, never: list[int] = (), same: list[list[int]] = (), k: int = K) -> ShelfTable:
    """Each row of C's k strongest links, at 8 bits."""
    s = np.array(c, dtype=float)
    np.fill_diagonal(s, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")[:, :k]
    strengths = np.take_along_axis(np.asarray(c, dtype=float), order, axis=1)
    strongest = strengths[:, 0]
    if (strongest <= 0).any():
        raise ValueError("a book's strongest link is not above 0: levels against it mean nothing")
    levels = np.maximum(1, np.rint(TOP * strengths / strongest[:, None])).astype(np.uint8)
    scale = np.array([shortest_float32(x) for x in strongest])
    return ShelfTable(order.astype(np.uint16), levels, scale, sorted(int(b) for b in never), [sorted(map(int, g)) for g in same])


def to_json(table: ShelfTable) -> dict:
    """shelf.json: ids as uint16 little-endian and levels as bytes, each in base64, row by row."""
    return {
        "k": int(table.ids.shape[1]),
        "top": TOP,
        "scale": [float(x) for x in table.scale],
        "ids": base64.b64encode(table.ids.astype("<u2").tobytes()).decode("ascii"),
        "levels": base64.b64encode(table.levels.astype(np.uint8).tobytes()).decode("ascii"),
        "same": table.same,
        "never": table.never,
    }


def from_json(d: dict) -> ShelfTable:
    n, k = len(d["scale"]), d["k"]
    ids = np.frombuffer(base64.b64decode(d["ids"]), dtype="<u2").reshape(n, k).astype(np.uint16)
    levels = np.frombuffer(base64.b64decode(d["levels"]), dtype=np.uint8).reshape(n, k)
    return ShelfTable(ids, levels, np.array(d["scale"], dtype=float), list(d["never"]), [list(g) for g in d["same"]])


def shelf_scores(table: ShelfTable, books) -> np.ndarray:
    """A shelf's score for every book: in ascending id order of the shelf's books, each link
    (i, level) of book j adds scale[j] * level to score[i], in float64."""
    score = np.zeros(table.n_items)
    for j in sorted({int(b) for b in books}):
        score[table.ids[j]] += table.scale[j] * table.levels[j]  # a row's ids are distinct
    return score


def sources(table: ShelfTable, books: list[int], book: int, total: float) -> list[tuple[int, float]]:
    """Each shelf book's share of a recommended book's score: its own link's scale * level over
    the score, the largest first (equal: lower id first)."""
    parts = []
    for j in books:
        at = np.flatnonzero(table.ids[j] == book)
        if at.size:
            parts.append((j, float(table.scale[j] * table.levels[j][at[0]]) / total))
    return sorted(parts, key=lambda x: (-x[1], x[0]))


def came_from(shares: list[tuple[int, float]]) -> list[int]:
    """The shelf books the line under a recommendation names: the largest share, and the next
    when it is SECOND_SOURCE or more."""
    named = [shares[0][0]]
    if len(shares) > 1 and shares[1][1] >= SECOND_SOURCE:
        named.append(shares[1][0])
    return named


def recommend(table: ShelfTable, shelf, n: int = 10) -> list[dict]:
    """The page's list for a shelf (repeats dropped, 1 to MAX_SHELF books): by score, highest
    first, equal scores the lower id first; never a shelf book, a book in `never`, or a second
    book of a `same` group (with a shelf book or one already listed); only scores above 0.
    Each with its score / TOP and its sources."""
    books = sorted({int(b) for b in shelf})
    if not 1 <= len(books) <= MAX_SHELF:
        raise ValueError(f"a shelf holds 1 to {MAX_SHELF} books, not {len(books)}")
    score = shelf_scores(table, books)
    group = {b: g for g, members in enumerate(table.same) for b in members}
    taken = {group[b] for b in books if b in group}
    blocked = set(books) | set(table.never)
    out = []
    for i in np.argsort(-score, kind="stable"):
        i = int(i)
        if score[i] <= 0:
            break
        if i in blocked or group.get(i, -1) in taken:
            continue
        if i in group:
            taken.add(group[i])
        out.append({"book": i, "score": float(score[i]) / TOP, "sources": sources(table, books, i, float(score[i]))})
        if len(out) == n:
            break
    return out


def score_readers(table: ShelfTable, train_items: list[np.ndarray]) -> np.ndarray:
    """benchmark users x books: each reader's training books as the shelf (all of them)."""
    return np.vstack([shelf_scores(table, items) for items in train_items])


def evaluate(table: ShelfTable, data, relevant: dict, popularity: np.ndarray, k: int = 10) -> tuple[dict, dict]:
    """The table on the held-out ratings, as the reports score a model (only a reader's training
    books are left out of their list): the means, and per reader (hit, ndcg) for paired tests."""
    scores = score_readers(table, data.train_items())
    train_items = data.train_items()
    return ranking_metrics(scores, train_items, relevant, popularity, k), ranking_per_user(scores, train_items, relevant, k)


def paired(a: np.ndarray, b: np.ndarray, draws: int = 5000, seed: int = 0) -> list[float]:
    """mean(a) - mean(b) over the same readers, and its 95% bootstrap interval (readers drawn
    with replacement, the same draw for both)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(draws)
    for d in range(draws):
        idx = rng.integers(0, len(a), len(a))
        diffs[d] = a[idx].mean() - b[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [float(a.mean() - b.mean()), float(lo), float(hi)]


def bootstrap(a: np.ndarray, draws: int = 5000, seed: int = 0) -> list[float]:
    """The 95% bootstrap interval of mean(a) over readers."""
    a = np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(draws)])
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]
