"""The shelf's table on the real data: its score on the held-out ratings, two shelves read when it
was designed, and that building it changes nothing in the demo's one-book lists. Slow: it builds
the blend's three tables (a few minutes)."""

import json

import pytest

from bookrec import export, shelf
from bookrec.interactions import load_interactions
from bookrec.metrics import relevant_items


@pytest.fixture(scope="module")
def built():
    data = load_interactions()
    tables = export.blend_tables(data)
    table = shelf.cut(shelf.one_table(*tables), sorted(export.never_recommended(data)))
    return data, tables, table


def test_the_table_scores_inside_the_blends_interval(built):
    data, _, table = built
    relevant = relevant_items(data.split.test, 4)
    m, each = shelf.evaluate(table, data, relevant, data.split.popularity())
    assert m["users"] == len(each["hit"]) == 2271
    assert m["hit_rate"] == pytest.approx(0.4786, abs=5e-5)
    assert m["ndcg"] == pytest.approx(0.1673, abs=5e-5)
    assert m["coverage"] == pytest.approx(0.704, abs=5e-4)
    lo, hi = export.results()["rows"][-1]["hit_rate_ci"]  # the blend's, as the page shows it
    assert (round(lo, 4), round(hi, 4)) == (0.4612, 0.5023) and lo <= m["hit_rate"] <= hi


def test_two_shelves_read_by_hand(built):
    _, _, table = built
    shown = [export.display_title(r["title"]) for r in export.openlibrary.read_details()]  # books.json's titles
    ids = lambda names: [shown.index(n) for n in names]  # noqa: E731
    first = shelf.recommend(table, ids(export.CROSS_CHECKS["Five books: fantasy, Anne Rice, Ender and Left Behind"]))
    tribulation, enders_shadow = ids(
        ["Tribulation Force: The Continuing Drama of Those Left Behind (Left Behind No. 2)", "Ender's Shadow"]
    )
    left_behind, hegemon = ids(["Left Behind: A Novel of the Earth's Last Days (Left Behind No. 1)", "Shadow of the Hegemon"])
    assert first[0]["book"] == tribulation and first[0]["score"] == pytest.approx(25.332, abs=5e-4)
    assert first[0]["sources"] == [(left_behind, 1.0)]
    assert first[1]["book"] == enders_shadow and first[1]["score"] == pytest.approx(22.288, abs=5e-4)
    assert shelf.came_from(first[1]["sources"]) == [hegemon]

    second = shelf.recommend(table, ids(export.CROSS_CHECKS["Five books: Nora Roberts, Hornby, Harry Potter, Ludlum"]))
    (heaven, dance) = ids(["Heaven and Earth", "Dance upon the Air"])
    assert second[0]["book"] == heaven and second[0]["score"] == pytest.approx(29.576, abs=5e-4)
    assert second[0]["sources"][0][0] == dance and second[0]["sources"][0][1] == pytest.approx(0.85, abs=5e-3)


def test_every_book_has_more_than_ten_to_list(built):
    _, _, table = built
    assert all(len(shelf.recommend(table, [i])) == 10 for i in range(table.n_items))


def test_the_table_changes_nothing_in_the_one_book_lists(built):
    """v2_similar with the tables the shelf is built from gives the site's similar.json."""
    _, tables, _ = built
    site = export.OUT / "similar.json"
    if not site.exists():
        pytest.skip("the site's folder is not here")
    keys = export.same_book_keys(export.openlibrary.read_details())
    assert export.v2_similar(keys, tables=tables) == json.loads(site.read_text(encoding="utf-8"))["v2"]
