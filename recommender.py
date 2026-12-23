"""Item-based movie recommender (KNN + cosine similarity) on MovieLens 100K.

Usage:
    python recommender.py evaluate
    python recommender.py recommend "Star Wars"
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = Path("ml-100k")
N_USERS, N_MOVIES = 943, 1682


def load_data():
    """Download MovieLens 100K on first use, then return (ratings, titles)."""
    if not (DATA_DIR / "u.data").exists():
        with urllib.request.urlopen(DATA_URL) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(".")
    ratings = pd.read_csv(
        DATA_DIR / "u.data", sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
    ).drop(columns="timestamp")
    titles = pd.read_csv(
        DATA_DIR / "u.item", sep="|", encoding="latin-1", header=None, usecols=[0, 1],
    ).set_index(0)[1]
    return ratings, titles


def item_user_matrix(ratings):
    """Rows are movies, columns are users, 0 means not rated."""
    return csr_matrix(
        (ratings.rating.astype(float), (ratings.movie_id - 1, ratings.user_id - 1)),
        shape=(N_MOVIES, N_USERS),
    )


def recommend(title, ratings, titles, n=10):
    """Return the n movies whose rating patterns are closest to the given title."""
    matches = titles[titles.str.contains(title, case=False, regex=False)]
    if matches.empty:
        raise ValueError(f"No movie title contains '{title}'")
    # When several titles match, use the one with the most ratings.
    counts = ratings.movie_id.value_counts()
    movie_id = max(matches.index, key=lambda m: counts.get(m, 0))
    matrix = item_user_matrix(ratings)
    model = NearestNeighbors(metric="cosine", algorithm="brute").fit(matrix)
    distances, indices = model.kneighbors(matrix[movie_id - 1], n_neighbors=n + 1)
    rows = [
        (titles[i + 1], 1 - d)
        for d, i in zip(distances[0], indices[0]) if i + 1 != movie_id
    ][:n]
    return titles[movie_id], pd.DataFrame(rows, columns=["title", "similarity"])


class ItemKNN:
    """Predict a rating from the k most similar movies the user has already rated.

    Ratings are stored as differences from each movie's average, so a movie that
    everybody likes does not look similar to another one only because of high scores.
    """

    def __init__(self, k=30, shrink=10):
        self.k, self.shrink = k, shrink

    def fit(self, train):
        rated = item_user_matrix(train).toarray()
        mask = rated > 0
        self.mean = train.rating.mean()
        counts = mask.sum(axis=1)
        # Movies with few ratings are pulled towards the global average.
        self.movie_mean = (rated.sum(axis=1) + self.shrink * self.mean) / (counts + self.shrink)
        self.diff = np.where(mask, rated - self.movie_mean[:, None], 0.0)
        self.mask = mask
        norms = np.linalg.norm(self.diff, axis=1)
        norms[norms == 0] = 1.0
        unit = self.diff / norms[:, None]
        common = mask.astype(float) @ mask.T.astype(float)
        self.similarity = (unit @ unit.T) * common / (common + self.shrink)
        return self

    def predict(self, users, movies):
        out = np.empty(len(users))
        for n, (u, m) in enumerate(zip(np.asarray(users) - 1, np.asarray(movies) - 1)):
            seen = np.flatnonzero(self.mask[:, u])
            sims = self.similarity[m, seen]
            top = np.argsort(sims)[-self.k:]
            top = top[sims[top] > 0]
            value = self.movie_mean[m]
            if len(top):
                value += sims[top] @ self.diff[seen[top], u] / sims[top].sum()
            out[n] = value
        return np.clip(out, 1, 5)


def scores(actual, predicted):
    return mean_squared_error(actual, predicted) ** 0.5, mean_absolute_error(actual, predicted)


def evaluate(ratings, seed=42):
    """Compare the model with two baselines on a held-out 20% of the ratings."""
    train, test = train_test_split(ratings, test_size=0.20, random_state=seed)

    # Choose k on a validation part of the training data, never on the test set.
    fit_part, validation = train_test_split(train, test_size=0.10, random_state=seed)
    candidates = {}
    for k in (10, 20, 30, 50, 80):
        model = ItemKNN(k=k).fit(fit_part)
        candidates[k] = scores(
            validation.rating, model.predict(validation.user_id, validation.movie_id))[0]
    best_k = min(candidates, key=candidates.get)

    model = ItemKNN(k=best_k).fit(train)
    results = {
        "Global average": np.full(len(test), train.rating.mean()),
        "Movie average": model.movie_mean[test.movie_id - 1],
        f"Item-based KNN (k={best_k})": model.predict(test.user_id, test.movie_id),
    }
    table = pd.DataFrame(
        {name: scores(test.rating, p) for name, p in results.items()}, index=["RMSE", "MAE"],
    ).T
    return table, candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("evaluate")
    rec = commands.add_parser("recommend")
    rec.add_argument("title")
    rec.add_argument("-n", type=int, default=10)
    args = parser.parse_args()

    ratings, titles = load_data()
    if args.command == "evaluate":
        table, _ = evaluate(ratings)
        print(table.round(4).to_string())
    else:
        movie, table = recommend(args.title, ratings, titles, args.n)
        print(f"Because you liked {movie}:")
        print(table.round(4).to_string(index=False))
