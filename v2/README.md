# The book recommender: data, models, test and demo

The code behind [saricmilos.com/projects/book-recommender](https://www.saricmilos.com/projects/book-recommender):
which ratings are about the same book, what the models learn from, the models, the test they are
scored on, and the export that writes the demo's data. Every number below comes from code in
this folder, and the tests check that code.

## Run it

```bash
cd v2
python -m venv .venv
.venv/Scripts/activate          # Windows; on macOS or Linux: source .venv/bin/activate
pip install -e ".[test]"
pytest                          # 158 tests, under 10 minutes
python -m bookrec.evaluate      # about 25 minutes: writes the reports in reports/ and data/books.csv
python -m bookrec.bookmap       # once: lays out the map of the books in data/book_map.csv
python -m bookrec.export        # 10 to 20 minutes: writes the demo's data into the site
```

Book details were fetched once from [Open Library](https://openlibrary.org) with
`python -m bookrec.openlibrary` (about 45 minutes at 1 request a second) and are committed in
`data/book_details.jsonl`, with the Open Library work of every rated edition in
`data/isbn_works.csv`, so nothing above needs the network. The same run keeps each book's
cover picture in the gitignored `data/openlibrary-cache/covers/`, from which the export makes
the small copies the site serves; without that folder the export keeps the site's copies.

## The books

A book is a work, not an edition. Ratings in Book-Crossing are of ISBNs, and one book has many:
"Bel Canto" and "Bel Canto: A Novel", the three titles of *The Hobbit*, the six serial parts of
*The Green Mile*. Editions with one main title and author are one book, and so are editions Open
Library files as one work; one title by two authors is two books ("Mortal Fear" by Greg Iles
and by Robin Cook), and real subtitles and volume numbers stay apart, so "Dune" and "Dune: House
Atreides" are two. The rules, each with its count, are in [the books report](reports/phase2-books.md),
and `tests/test_books_on_data.py` pins their counts on the data. The benchmark holds 2,366 books;
their editions are 8,884 ISBNs.

Every book is found on Open Library through one of its editions: 99.9% have a cover, 86.8% a
description and 99% subjects, for the text model and the demo. The authors are kept from the
rated editions, and a work whose title and author match the book's is preferred.

## What the models learn from

One rule (`bookrec/interactions.py`):

> Training may use any interaction in Book-Crossing with one of the 2,366 books, by any user,
> rated (1-10) or not (0: the user had the book but gave no rating), except one that covers a
> user and book whose rating is held out, through any edition of the book.

That is 280,205 interactions, a median of 81 a book: the benchmark's 45,047 training ratings,
its readers' 2,870 further ratings and 94,449 unrated books, and 137,839 interactions of 45,960
other readers. A book a user has in training, rated or not, is never recommended to them.
More data helps every similarity model: at fixed settings EASE goes from NDCG@10 0.108 on the
benchmark's ratings alone to 0.150, and RP3beta from 0.096 to 0.152.

## The test

1. The benchmark: 1–10 ratings by readers and of books with at least 10 ratings each.
2. The split: a fifth of each reader's ratings held out (seed 42), 11,052 ratings; training as above.
3. What is scored: each reader's ten; a hit is a held-out book they rated 4 or more (2,271 readers
   have one).
4. Scored once: every setting is chosen on a validation set, a fifth of each reader's training
   ratings (seed 7, 9,110 ratings), and each chosen model then scores the held-out ratings once.

`bookrec/data.py` makes the split, `tests/test_v1_reproduction.py` pins its fingerprint, and
`bookrec/metrics.py` has a worked example in the tests for every metric.

## The models

All in `bookrec/topn.py` and `bookrec/text.py`, tuned on the validation set
([the models report](reports/phase3-models.md) has every setting tried):

| Model | Settings chosen | Hit rate | 95% interval | NDCG@10 | Coverage |
|---|---|---|---|---|---|
| The most popular books | none | 16.8% | 15.3–18.4% | 0.033 | 2.1% |
| Text (TF-IDF) | 10 nearest | 32.6% | 30.7–34.6% | 0.107 | 59.4% |
| User kNN | 400 neighbours | 36.4% | 34.4–38.4% | 0.117 | 70.4% |
| Item kNN (cosine) | 5 nearest, shrink 10 | 42.2% | 40.2–44.3% | 0.140 | 50.6% |
| RP3beta | α 0.8, β 0.6, 1,000 links a book | 46.1% | 44.0–48.1% | 0.160 | 61.9% |
| EASE | λ 50 | 46.4% | 44.4–48.5% | 0.161 | 59.0% |
| **The blend** | EASE 0.2, RP3beta 0.7, text 0.1 (20 nearest) | **48.2%** | **46.1–50.2%** | **0.172** | 63.2% |

- **EASE** rebuilds each book from a reader's other books with one closed-form linear model:
  $P = (X^\top X + \lambda I)^{-1}$, $B_{ij} = -P_{ij}/P_{jj}$, $B_{ii} = 0$.
- **RP3beta** walks from a book to its readers and on to their books, and divides by the
  popularity of the book it reaches, so bestsellers don't fill every list.
- **The text model** compares books by the words of their title, author and Open Library
  subjects and description, weighted by TF-IDF. On its own it recommends little-read books, and
  it finds 12.6% of the held-out ratings among the less-read half of the books (the 1,167 with
  fewer than 81 training interactions), where EASE finds 8.8%.
- **The blend** turns each reader's scores from the three into z-scores over the books the reader
  could be recommended and adds them with weights chosen on the validation set. It finds 12.8% of
  the less-read half's held-out ratings, more than any model alone.

## The demo

The page runs with no server. `bookrec/export.py` works out, for each of the 2,366 books, the
ten books the blend recommends to a reader of that book (trained on all interactions, at the
settings the models report chose, which it writes into `results.json` as `settings`), and writes
them, with each book's title, author, year, cover (a 180-pixel WebP copy the site serves itself)
and a short description, into the site. It also writes the page's results, with a 95% interval
for each hit rate, and the numbers behind the page's findings (`bookrec/findings.py`), so every
number on the page comes from the data.

Three rules shape what the demo shows, and none changes the model or its scores:

- **One edition per list.** Should two books still be editions of one (the same title and author
  but for a volume number in brackets or an abbreviation spelled out), a list shows one of them.
- **Wild Animus is never recommended.** Its publisher gave copies away through BookCrossing by
  the thousand, so its 2,480 readers (twice the next book's, with a mean rating of 4.4 against
  a typical 7.7) say who received a copy, not who chose it. The rule, more than 1,000 readers
  and a mean rating below 5, picks no other book.
- **Descriptions in English, as plain text.** Open Library's descriptions come in seven
  languages and in Markdown, some with a shop's leftovers ("This deluxe trade paperback
  edition…"). The export keeps the English paragraphs as plain text, without the leftovers.

### A shelf of books, scored in the browser

A visitor can put several books on a shelf and get one list of ten, worked out in the browser,
each recommendation saying which of their books brought it. Each of the blend's three models
scores a reader as a sum over their books: it is a book-to-book table, and a reader's score for
a book adds up that book's links from the books they have. The blend then puts each reader's
three sums on one scale before weighing them. The shelf keeps the sum and moves the scaling
into the table, `bookrec/shelf.py`:

$$C[j,i] = \sum_m w_m \, T_m[j,i] \, / \, \sigma_m(j)$$

with $\sigma_m(j)$ the spread of book $j$'s row in model $m$ (as the blend scales a reader of
book $j$ alone) and the weights 0.2, 0.7 and 0.1. Each book keeps its 50 strongest links, each
stored in one byte against the row's strongest: `shelf.json`, 496 kB, 311 kB gzipped, loaded
when a second book goes on the shelf. A shelf's score for a book is the plain sum of its links
from the shelf's books, so each shelf book's part of it is exact: the line under a
recommendation names the book with the largest part, and a second when its part is a quarter
or more ("From *Voyager*"; "From *Merrick* and *Servant of the Bones*").

Scored as every model above is, with each reader's training books as the shelf:

| Model | Hit rate | 95% interval | NDCG@10 | Coverage |
|---|---|---|---|---|
| The blend | 48.2% | 46.1–50.2% | 0.172 | 63.2% |
| The shelf's table: 50 links a book, one byte each | 47.9% | 45.8–49.9% | 0.167 | 70.4% |

Paired on the same 2,271 readers, the table's hit rate is 0.3 points from the blend's (95%
bootstrap interval −1.6 to +1.0). The export scores the table this way on every run and
writes its row into the page's results, and the page's scorer is checked against 36 shelves
the export writes with their lists, scores and sources (`scripts/book-recommender/fixtures.json`
in the site); all 1,083 of their numbers come out equal to the bit.

The page's five small figures read their own files, written by `bookrec/figures.py`; the map
of the books lays them out by who reads them together (`bookrec/bookmap.py`, once, into
`data/book_map.csv`).

## Code

- `bookrec/data.py`: the train/held-out split, made by the code in `../v1/` (imported, never changed).
- `bookrec/books.py`: which ratings are about the same book.
- `bookrec/openlibrary.py`: book details from Open Library, and each rated edition's work, fetched once and cached.
- `bookrec/interactions.py`: the training data, the rule above, and the validation set.
- `bookrec/topn.py`: popularity, item and user kNN, RP3beta and EASE.
- `bookrec/text.py`: the text model.
- `bookrec/stage3.py`: the tuning, the blend, and the models report.
- `bookrec/export.py`: the demo's data, written into saricmilos.com.
- `bookrec/shelf.py`: a shelf's table, its scorer and where each recommendation came from.
- `bookrec/figures.py`: the data of the page's five small figures.
- `bookrec/bookmap.py`: the map of the books, laid out once.
- `bookrec/findings.py`: the numbers behind the page's findings.
- `bookrec/metrics.py`: rating errors and top-10 metrics.
- `bookrec/models.py`: rating baselines and the similarity tables.
- `bookrec/evaluate.py`: runs everything and writes the reports.
- `tests/`: small worked examples for every metric, rule and model; the split's fingerprint;
  the reviewed counts of the book rules on the real data; the shelf on made-up tables and on the
  data.

The library versions are pinned; `tests/test_v1_reproduction.py` must still pass before they move.
