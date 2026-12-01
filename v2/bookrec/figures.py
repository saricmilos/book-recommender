"""Stage 4: the data behind the five small figures on the demo's page, one file each, written by
export.py beside the demo's data. Books are given by book ID with their title as the demo shows
it, so each figure needs only its own file (the map takes its titles from books.json, which the
demo has loaded already).

- fig-readers.json: what a 0 means. Six benchmark readers' rated and unrated books, and what
  adding the unrated books and other readers did to EASE (findings.json's numbers).
- fig-pairs.json: two books and the readers they share. Eight books, their readers and the
  readers of both, for the cosine.
- fig-popular.json: why a popular book crowds a list. For the demo's six books, the ten by
  shared readers alone and the blend's ten; and how each kind of list spreads over all books.
- fig-test.json: how the test hides books. Ten benchmark readers: their training books, their
  held-out books rated 4 or more, and the blend's ten for them.
- map.json: the books laid out by who reads them together (bookmap.py), on a 1,000 grid.
"""

from __future__ import annotations

import numpy as np

from bookrec import bookmap
from bookrec.interactions import Interactions

# The demo's six books (the page's CHIPS), then two for the pairs figure: a book that shares
# readers with The Cat in the Hat, and a bestseller that shares about as many with far more readers
DEMO_BOOKS = ["The Cat in the Hat", "Charlotte's Web", "Pride and Prejudice", "The Little Prince", "Jurassic Park", "Ender's Game"]
PAIR_BOOKS = DEMO_BOOKS + ["Green Eggs and Ham", "The Lovely Bones"]
READERS_SEED = 0
READERS_SHOWN = 6
READERS_MAX_BOOKS = 40  # rows of dots that fit a phone
TEST_SEED = 7
TEST_READERS = 10
TEST_MAX_BOOKS = 25


def book_id(titles: list[str], title: str) -> int:
    ids = [i for i, t in enumerate(titles) if t == title]
    if len(ids) != 1:
        raise RuntimeError(f'The figures name "{title}", which the demo has {len(ids)} times: choose another in figures.py')
    return ids[0]


def readers(data: Interactions, found: dict) -> dict:
    """Six benchmark readers with at most READERS_MAX_BOOKS books, drawn with READERS_SEED: how
    many of their books they rated and how many they only have (a 0)."""
    t = data.train[data.train["user_idx"] < data.n_benchmark_users]
    g = t.groupby("user_idx")["explicit"].agg(["sum", "size"])
    eligible = g[(g["size"] <= READERS_MAX_BOOKS) & (g["sum"] > 0) & (g["size"] > g["sum"])].index.to_numpy()
    picked = sorted(np.random.default_rng(READERS_SEED).choice(eligible, READERS_SHOWN, replace=False).tolist())
    ratings = found["ratings"]
    return {
        "readers": [{"rated": int(g.loc[u, "sum"]), "unrated": int(g.loc[u, "size"] - g.loc[u, "sum"])} for u in picked],
        "interactions": found["interactions"],
        "zeros": ratings[0],
        "ease_ndcg": found["ease_ndcg"],
        "median_readers": {"ratings_only": found["books"]["median_v1_ratings"], "all": found["books"]["median_v2_readers"]},
    }


def pairs(counts: np.ndarray, titles: list[str]) -> dict:
    """PAIR_BOOKS: their readers (the diagonal of the co-occurrence counts) and readers of both."""
    ids = [book_id(titles, t) for t in PAIR_BOOKS]
    return {
        "books": [{"book": i, "title": titles[i], "readers": int(counts[i, i])} for i in ids],
        "both": [[int(counts[i, j]) for j in ids] for i in ids],
    }


def by_shared_readers(counts: np.ndarray, never: set[int], n: int = 10) -> list[list[int]]:
    """Each book's n books with the most readers in common, not itself and not `never`; equal
    counts, the lower ID first."""
    c = np.array(counts, dtype=float)
    np.fill_diagonal(c, -np.inf)
    c[:, sorted(never)] = -np.inf
    return np.argsort(-c, axis=1, kind="stable")[:, :n].tolist()


def spread(lists: list[list[int]], titles: list[str], readers_: np.ndarray, top: int = 2) -> dict:
    """How a kind of list spreads over the books: the books in the most lists and the share of
    lists each is in, how many different books are listed, and a listed book's mean readers."""
    counts = np.bincount([j for row in lists for j in row], minlength=len(titles))
    most = np.argsort(-counts, kind="stable")[:top]
    return {
        "most_listed": [{"book": int(j), "title": titles[j], "share": float(counts[j] / len(lists))} for j in most],
        "books_listed": int((counts > 0).sum()),
        "mean_readers": float(np.mean([readers_[j] for row in lists for j in row])),
    }


def popular(counts: np.ndarray, model_lists: list[list[int]], titles: list[str], readers_: np.ndarray, never: set[int]) -> dict:
    """For the demo's six books, the ten by shared readers and the blend's ten (similar.json's),
    each with title and readers; and both kinds of list over all the books."""
    shared = by_shared_readers(counts, never)
    item = lambda j: {"book": int(j), "title": titles[j], "readers": int(readers_[j])}  # noqa: E731
    books = []
    for t in DEMO_BOOKS:
        i = book_id(titles, t)
        books.append({"book": i, "title": t, "readers": int(readers_[i]),
                      "shared": [item(j) for j in shared[i]], "model": [item(j) for j in model_lists[i]]})
    return {"books": books, "shared": spread(shared, titles, readers_), "model": spread(model_lists, titles, readers_)}


def test(data: Interactions, relevant: dict, scores: np.ndarray, titles: list[str], hit_rate: float) -> dict:
    """Ten benchmark readers with at most TEST_MAX_BOOKS training books and a held-out book rated
    4 or more, drawn with TEST_SEED: their books, the held-out ones, and the blend's ten (the
    report's protocol: only their training books left out)."""
    from bookrec.metrics import top_k

    train_items = data.train_items()
    eligible = sorted(u for u in relevant if len(train_items[u]) <= TEST_MAX_BOOKS)
    picked = sorted(np.random.default_rng(TEST_SEED).choice(eligible, TEST_READERS, replace=False).tolist())
    named = lambda ids: [{"book": int(j), "title": titles[j]} for j in ids]  # noqa: E731
    shown = []
    for u in picked:
        ten = top_k(scores[u], train_items[u], 10).tolist()
        hidden = sorted(relevant[u])
        shown.append({"has": named(sorted(train_items[u].tolist())), "hidden": named(hidden), "ten": named(ten),
                      "hits": [j for j in ten if j in relevant[u]]})
    return {
        "readers": shown,
        "hit_rate": hit_rate,
        "users": len(relevant),
        "median_hidden": float(np.median([len(r) for r in relevant.values()])),
    }


def book_map(xy: np.ndarray, lists: list[list[int]]) -> dict:
    grid = bookmap.on_grid(xy)
    return {"x": grid[:, 0].tolist(), "y": grid[:, 1].tolist(), "agreement": bookmap.agreement(grid, lists)}
