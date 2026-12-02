# Book Recommender

Put the books you liked on a shelf and get ten more, each saying which of your books brought it.
Learned from the Book-Crossing data: 1,149,780 interactions, 278,858 readers and 271,360
books. For 48 readers in 100 it puts one of their own held-out books in their ten.

**Live demo: [saricmilos.com/projects/book-recommender](https://www.saricmilos.com/projects/book-recommender)**,
with no server: one book's ten are worked out ahead of time, a shelf's ten in your browser.

[![A shelf of three books and the ten it recommends, each with the shelf book it came from](docs/shelf.webp)](https://www.saricmilos.com/projects/book-recommender)

## How it works

```mermaid
flowchart LR
    R["Book-Crossing<br/>280,205 interactions<br/>with 2,366 books"] --> E["EASE"]
    R --> P["RP3beta"]
    D["Open Library<br/>titles, subjects,<br/>descriptions"] --> T["Text model<br/>(TF-IDF)"]
    E -- "0.2" --> B["The blend"]
    P -- "0.7" --> B
    T -- "0.1" --> B
    B --> S["The shelf's table<br/>50 links a book, 8 bits<br/>496 kB, 311 kB gzipped"]
    S --> W["Your browser<br/>adds up the shelf's links"]
```

Three models each score a book for a reader as a sum over the reader's books: **EASE**, a linear
model that rebuilds each book from a reader's other books; **RP3beta**, a walk from a book to its
readers and on to their books, divided by how popular the book reached is; and a **text model**
that compares books by the words of their title, author, subjects and description. The blend
puts each model's scores on one scale and weighs them 0.2, 0.7 and 0.1, weights chosen on a
validation set. For the browser the blend becomes one table of each book's 50 strongest links,
so a shelf's score for a book is the plain sum of its links from the shelf's books, and each
shelf book's part of it is exact: that part is the "From …" under each recommendation.

## Results

Every model below learns from the same 280,205 interactions and is scored once on the same
held-out ratings of 2,271 readers:

| Model | Hit rate | 95% interval | NDCG@10 | Coverage |
|---|---|---|---|---|
| The most popular books, for everyone | 16.8% | 15.3–18.4% | 0.033 | 2.1% |
| Text model (TF-IDF) | 32.6% | 30.7–34.6% | 0.107 | 59.4% |
| User-to-user collaborative filtering (kNN) | 36.4% | 34.4–38.4% | 0.117 | 70.4% |
| Item-to-item collaborative filtering (cosine kNN) | 42.2% | 40.2–44.3% | 0.140 | 50.6% |
| RP3beta | 46.1% | 44.0–48.1% | 0.160 | 61.9% |
| EASE | 46.4% | 44.4–48.5% | 0.161 | 59.0% |
| **The blend: EASE, RP3beta and text** | **48.2%** | **46.1–50.2%** | **0.172** | 63.2% |
| The shelf's table in the browser: 50 links a book, 8 bits | 47.9% | 45.8–49.9% | 0.167 | 70.4% |

Hit rate: the share of readers with at least one held-out book in their ten (Wilson interval).
Coverage: the share of the 2,366 books recommended to anyone. Paired on the same readers, the
shelf's table is 0.3 points from the blend in hit rate (95% bootstrap interval −1.6 to +1.0).
The text model finds 12.6% of the held-out ratings among the less-read half of the books,
where EASE finds 8.8%, and the blend 12.8%.

**The test, in four lines:**

1. The benchmark: 1–10 ratings by readers and of books with at least 10 ratings each, books
   identified by their Open Library work so editions are one book (2,366 books).
2. The split: a fifth of each reader's ratings held out (seed 42); training may use any other
   Book-Crossing interaction with those books, rated or not, but none of a held-out reader and book.
3. What is scored: each reader's ten, never a book they already have; a hit is a held-out book
   they rated 4 or more.
4. Scored once: every setting was chosen on a validation set cut from training (a fifth of each
   reader's training ratings, seed 7), then each chosen model scored the held-out ratings once.

The full tables, every setting tried and the training data's counts are in
[`v2/reports/phase3-models.md`](v2/reports/phase3-models.md).

## Run it

```bash
cd v2
python -m venv .venv
.venv/Scripts/activate          # Windows; on macOS or Linux: source .venv/bin/activate
pip install -e ".[test]"
pytest                          # 158 tests, under 10 minutes
python -m bookrec.evaluate      # about 25 minutes: the reports in reports/ and data/books.csv
python -m bookrec.bookmap       # once: lays out the map of the books in data/book_map.csv
python -m bookrec.export        # 10 to 20 minutes: the demo's data, written into the site
```

[`v2/README.md`](v2/README.md) describes the data, the models, the demo and the code file by
file. The first version of the project, from 2025, is in [`v1/`](v1/).

## Data

[`datasets/`](datasets/) holds Book-Crossing's `Books.csv`, `Ratings.csv` and `Users.csv`, as
Kaggle serves them in the
[Book Recommendation Dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)
(Ziegler and others, 2005). Book details, descriptions and covers come from
[Open Library](https://openlibrary.org), fetched once and kept in `v2/data/`.

## License

[MIT](LICENSE)
