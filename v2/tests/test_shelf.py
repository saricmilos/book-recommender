"""The shelf's table and scorer on small made-up tables, worked by hand."""

import json

import numpy as np
import pytest

from bookrec import bookmap, figures, shelf
from bookrec.metrics import ranking_metrics, ranking_per_user


def table(ids, levels, scale, never=(), same=()):
    return shelf.ShelfTable(np.array(ids, dtype=np.uint16), np.array(levels, dtype=np.uint8),
                            np.array(scale, dtype=float), list(never), [list(g) for g in same])


def test_one_table_scales_each_row_without_its_own_cell():
    # Row 0 of A without its own cell is (1, 3): sd 1. Row 1: (2, 2): sd 0, taken as 1.
    a = np.array([[9.0, 1, 3], [2, 9, 2], [0, 4, 9]])
    zero = np.zeros((3, 3))
    c = shelf.one_table({"ease": a, "rp3beta": zero, "text": zero}, {"ease": 0.5, "rp3beta": 0.3, "text": 0.2})
    assert c[0].tolist() == [0, 0.5, 1.5]
    assert c[1].tolist() == [1.0, 0, 1.0]
    assert c[2].tolist() == pytest.approx([0, 1.0, 0])  # (0, 4): sd 2


def test_one_table_adds_the_models_weighted():
    a = np.array([[0.0, 1, 3], [1, 0, 3], [1, 3, 0]])
    c = shelf.one_table({"ease": a, "rp3beta": 2 * a, "text": a}, {"ease": 0.2, "rp3beta": 0.7, "text": 0.1})
    assert c == pytest.approx(shelf.one_table({"ease": a, "rp3beta": a, "text": a}, {"ease": 1, "rp3beta": 0, "text": 0}))


def test_cut_keeps_the_strongest_links_at_8_bits():
    c = np.array([
        [0.0, 2.0, 4.0, 1.0, 4.0],
        [1.0, 0.0, 1.0, 1.0, -3.0],
        [1.0, 1.0, 0.0, 1.0, 1.0],
        [5.0, 0.0, 0.0, 0.0, 0.5],
        [1.0, 2.0, 3.0, 4.0, 0.0],
    ])
    t = shelf.cut(c, never=[4], same=[[3, 1]], k=3)
    assert t.ids.tolist()[0] == [2, 4, 1]  # equal strengths: the lower id first
    assert t.levels.tolist()[0] == [255, 255, 128]  # round(255 * 2 / 4) = 128 (127.5, to even)
    assert t.ids.tolist()[1] == [0, 2, 3]
    assert t.ids.tolist()[3] == [0, 4, 1]
    assert t.levels.tolist()[3] == [255, 26, 1]  # 25.5 to even is 26; 0 is kept at the floor, 1
    assert t.scale.tolist() == [4.0, 1.0, 1.0, 5.0, 4.0]
    assert t.never == [4] and t.same == [[1, 3]]


def test_cut_refuses_a_row_with_nothing_above_zero():
    with pytest.raises(ValueError):
        shelf.cut(np.array([[0.0, -1.0], [1.0, 0.0]]), k=1)


def test_the_scale_is_what_the_page_parses():
    x = 25.33212345678
    assert shelf.shortest_float32(x) == float(str(np.float32(x)))
    assert np.float32(shelf.shortest_float32(x)) == np.float32(x)
    assert json.loads(json.dumps(shelf.shortest_float32(0.1))) == shelf.shortest_float32(0.1) == 0.1


def test_json_round_trip():
    t = table([[1, 2], [0, 2], [1, 0]], [[255, 3], [255, 255], [255, 1]], [0.5, 1.25, 3.0], never=[2], same=[[0, 1]])
    d = json.loads(json.dumps(shelf.to_json(t)))
    assert d["k"] == 2 and d["top"] == 255 and d["never"] == [2] and d["same"] == [[0, 1]]
    back = shelf.from_json(d)
    assert back.ids.tolist() == t.ids.tolist() and back.levels.tolist() == t.levels.tolist()
    assert back.scale.tolist() == t.scale.tolist()
    # ids are uint16 little-endian, levels bytes, row by row
    import base64

    assert base64.b64decode(d["ids"]) == bytes([1, 0, 2, 0, 0, 0, 2, 0, 1, 0, 0, 0])
    assert base64.b64decode(d["levels"]) == bytes([255, 3, 255, 255, 255, 1])


SMALL = table(
    ids=[[3, 4, 1], [3, 2, 5], [4, 5, 0], [0, 1, 4], [0, 2, 5], [0, 1, 2]],
    levels=[[255, 100, 10], [255, 200, 50], [255, 51, 1], [255, 128, 2], [255, 255, 1], [255, 1, 1]],
    scale=[2.0, 1.0, 0.5, 1.0, 1.0, 1.0],
)


def test_shelf_scores_add_each_books_links():
    s = shelf.shelf_scores(SMALL, [1, 0, 0])  # repeats dropped
    assert s.tolist() == [0, 20, 200, 510 + 255, 200, 50]


def test_recommend_orders_filters_and_names_the_sources():
    listed = shelf.recommend(SMALL, [0, 1])
    # 3: 510 + 255; 2: 200 (book 1 only) and 4: 200 (book 0 only), equal, the lower id first; 5: 50
    assert [x["book"] for x in listed] == [3, 2, 4, 5]
    assert listed[0]["score"] == 765 / 255
    assert listed[0]["sources"] == [(0, 510 / 765), (1, 255 / 765)]
    assert shelf.came_from(listed[0]["sources"]) == [0, 1]  # 1/3 is 25% or more
    assert listed[1]["sources"] == [(1, 1.0)] and shelf.came_from(listed[1]["sources"]) == [1]


def test_recommend_breaks_ties_by_the_lower_id():
    t = table([[1, 2], [0, 2], [0, 1]], [[255, 255], [255, 255], [255, 255]], [1.0, 1.0, 1.0])
    assert [x["book"] for x in shelf.recommend(t, [0])] == [1, 2]


def test_recommend_leaves_out_never_and_a_second_book_of_one():
    t = table(SMALL.ids, SMALL.levels, SMALL.scale, never=[3], same=[[2, 4], [5, 0]])
    listed = [x["book"] for x in shelf.recommend(t, [0, 1])]
    assert 3 not in listed  # never, though it scores highest
    assert listed == [2]  # 2 and 4 are one book: the first listed; 5 is one book with shelf book 0
    # a book never recommended still brings its links when it is on the shelf
    assert [x["book"] for x in shelf.recommend(t, [3])] == [0, 1, 4]


def test_recommend_keeps_only_scores_above_zero_and_ten_at_most():
    assert [x["book"] for x in shelf.recommend(SMALL, [5])] == [0, 1, 2]
    with pytest.raises(ValueError):
        shelf.recommend(SMALL, [])
    big = table(np.tile(np.arange(13), (14, 1))[:, :12] + 1, np.full((14, 12), 255), np.ones(14))
    assert len(shelf.recommend(big, [0])) == 10
    with pytest.raises(ValueError):
        shelf.recommend(big, list(range(13)))


def test_came_from_names_a_second_book_at_a_quarter():
    assert shelf.came_from([(4, 0.76), (2, 0.24)]) == [4]
    assert shelf.came_from([(4, 0.75), (2, 0.25)]) == [4, 2]
    assert shelf.came_from([(4, 1.0)]) == [4]


def test_score_readers_is_the_scorer_for_each_reader():
    s = shelf.score_readers(SMALL, [np.array([0, 1]), np.array([], dtype=int), np.array([5])])
    assert s[0].tolist() == shelf.shelf_scores(SMALL, [0, 1]).tolist()
    assert s[1].tolist() == [0] * 6


def test_per_user_metrics_average_to_the_ranking_metrics():
    rng = np.random.default_rng(0)
    scores = rng.random((5, 8))
    train = [np.array([0]), np.array([1, 2]), np.array([], dtype=int), np.array([7]), np.array([3])]
    relevant = {0: {1, 2}, 1: {0}, 3: {6}, 4: {5, 4, 1}}
    each = ranking_per_user(scores, train, relevant, 3)
    means = ranking_metrics(scores, train, relevant, np.ones(8), 3)
    assert each["hit"].mean() == pytest.approx(means["hit_rate"]) and each["ndcg"].mean() == pytest.approx(means["ndcg"])


def test_paired_difference_and_its_interval():
    a, b = np.array([1, 1, 0, 1]), np.array([1, 0, 0, 1])
    d, lo, hi = shelf.paired(a, b, draws=2000)
    assert d == 0.25 and 0 <= lo <= d <= hi <= 0.75
    assert shelf.paired(a, a) == [0, 0, 0]


def test_map_on_a_grid_keeps_distances():
    g = bookmap.on_grid(np.array([[0.0, 0.0], [2.0, 1.0], [1.0, 0.5]]), size=101)
    assert g.tolist() == [[0, 0], [100, 50], [50, 25]]


def test_map_agreement():
    grid = np.array([[0, 0], [1, 0], [10, 0], [11, 0]])
    assert bookmap.agreement(grid, [[1], [0], [3], [2]], near=1) == 1.0
    assert bookmap.agreement(grid, [[2], [0], [3], [2]], near=1) == 0.75


def test_lists_by_shared_readers_and_their_spread():
    counts = np.array([[5, 3, 3, 1], [3, 4, 2, 0], [3, 2, 9, 1], [1, 0, 1, 2]])
    assert figures.by_shared_readers(counts, never={2}, n=2) == [[1, 3], [0, 3], [0, 1], [0, 1]]
    s = figures.spread([[1, 3], [0, 3], [0, 1], [0, 1]], ["a", "b", "c", "d"], np.array([5, 4, 9, 2]), top=1)
    assert s["most_listed"] == [{"book": 0, "title": "a", "share": 0.75}]
    assert s["books_listed"] == 3 and s["mean_readers"] == pytest.approx((4 + 2 + 5 + 2 + 5 + 4 + 5 + 4) / 8)
