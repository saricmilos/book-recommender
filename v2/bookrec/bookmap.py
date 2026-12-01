"""Stage 4: the 2,366 books as a map, laid out by who reads them together, for the demo's page.

The shelf's table before it is cut (shelf.one_table: every link of the blend's three models on
one scale), made symmetric (the stronger of a pair's two links), 48 factors by truncated SVD,
each book's factors normalised, then t-SNE by cosine. Laid out once and committed as
data/book_map.csv (book_id, x, y), like book_details.jsonl, so the export never lays the books
out again: t-SNE's result can move with the machine and the library's version.

    python -m bookrec.bookmap        # about two minutes
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE

from bookrec.paths import DATA

MAP = DATA / "book_map.csv"
FACTORS = 48
PERPLEXITY = 30


def layout(c: np.ndarray, seed: int = 0) -> np.ndarray:
    """books x 2."""
    sym = np.maximum(c, c.T)
    f = TruncatedSVD(FACTORS, random_state=seed).fit_transform(sym)
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    return TSNE(metric="cosine", init="random", perplexity=PERPLEXITY, random_state=seed).fit_transform(f)


def read_map() -> np.ndarray:
    m = pd.read_csv(MAP)
    if not (m["book_id"].to_numpy() == np.arange(len(m))).all():
        raise ValueError("data/book_map.csv is not one row per book in book_id order: run python -m bookrec.bookmap")
    return m[["x", "y"]].to_numpy()


def on_grid(xy: np.ndarray, size: int = 1000) -> np.ndarray:
    """The map as whole numbers 0 to size - 1, one scale for both axes so distances keep."""
    lo = xy.min(axis=0)
    span = (xy.max(axis=0) - lo).max()
    return np.rint((xy - lo) / span * (size - 1)).astype(int)


def agreement(grid: np.ndarray, lists: list[list[int]], near: int = 50) -> float:
    """Of each book's list, the share that lies among its `near` nearest books on the map,
    averaged over the books."""
    xy = grid.astype(float)
    shares = []
    for i, listed in enumerate(lists):
        d = ((xy - xy[i]) ** 2).sum(axis=1)
        d[i] = np.inf
        nearest = set(np.argsort(d, kind="stable")[:near].tolist())
        shares.append(sum(j in nearest for j in listed) / len(listed))
    return float(np.mean(shares))


def main() -> None:
    from bookrec import export, shelf
    from bookrec.interactions import load_interactions

    tables, weights = export.blend_tables(load_interactions())
    write_map(layout(shelf.one_table(tables, weights)))


def write_map(xy: np.ndarray) -> None:
    pd.DataFrame({"book_id": np.arange(len(xy)), "x": xy[:, 0].round(4), "y": xy[:, 1].round(4)}).to_csv(MAP, index=False)
    print(f"Wrote {MAP}: {len(xy):,} books")


if __name__ == "__main__":
    main()
