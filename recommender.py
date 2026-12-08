"""Content-based Roblox game recommender.

Two retrieval strategies share one ranking pipeline.  The default is item-based
k-nearest neighbours over the weighted feature matrix: a candidate is scored by
its similarity to the k closest games the user liked.  ``method="kmeans"``
instead scores candidates against the centroids of the KMeans clusters that
contain the liked games.  Both are re-ranked with MMR and novelty slots.

Two different game files are used on purpose:

games_index.csv: (the full export) lets a user name *any* game as a
    favourite, even one that was cleaned out of the recommendation pool.
games_clean.csv: (the cut-down, filtered catalogue) is what we actually
    recommend from, so users never get dead or badly rated games.
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

import features as F

DISPLAY_COLUMNS = ["universe_id", "name", "genre", "active_players", "rating"]

# Item-based k-NN: a candidate is scored against its k closest *liked* games,
# and only catalogue neighbours of the likes are considered at all.  k=1 is the
# classic nearest-neighbour vote; larger k blends several tastes together.
# The KMeans strategy reuses k_neighbors as the number of liked clusters blended
# into each score.
K_NEIGHBORS = 1
CANDIDATE_POOL = 300
N_CLUSTERS = 50
KMEANS_RANDOM_STATE = 0
KMEANS_N_INIT = 10

def _zscore(values):
    """Standardise a Series/array using population standard deviation."""
    return (values - values.mean()) / (values.std(ddof=0) + 1e-9)

def _unit_rows(matrix):
    """Row-normalise a 2-D array; empty rows stay zero."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms

class FeedbackStore:
    """Tiny JSON store for the games a player likes / dislikes."""

    def __init__(self, path="feedback.json"):
        self.path = path
        self.data = {"likes": [], "dislikes": []}
        self.load()

    def load(self):
        if not os.path.exists(self.path):
            return self
        try:
            with open(self.path, encoding="utf-8") as fh:
                raw = json.load(fh)
        except (json.JSONDecodeError, OSError):
            return self

        for kind in ("likes", "dislikes"):
            self.data[kind] = [
                {
                    "universe_id": int(entry["universe_id"]),
                    "name": str(entry.get("name", "")),
                }
                for entry in raw.get(kind, [])
                if isinstance(entry, dict) and "universe_id" in entry
            ]
        return self

    def save(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2, ensure_ascii=False)

    def entries(self, kind):
        return list(self.data[kind])

    def ids(self, kind):
        return {int(e["universe_id"]) for e in self.data[kind]}

    def add(self, kind, universe_id, name):
        other = "dislikes" if kind == "likes" else "likes"
        universe_id = int(universe_id)
        self.data[kind] = [e for e in self.data[kind] if e["universe_id"] != universe_id]
        self.data[other] = [e for e in self.data[other] if e["universe_id"] != universe_id]
        self.data[kind].append({"universe_id": universe_id, "name": str(name)})
        self.save()

    def remove(self, kind, universe_id):
        universe_id = int(universe_id)
        before = len(self.data[kind])
        self.data[kind] = [e for e in self.data[kind] if e["universe_id"] != universe_id]
        if len(self.data[kind]) != before:
            self.save()
            return True
        return False

    def clear(self):
        self.data = {"likes": [], "dislikes": []}
        self.save()

class GameRecommender:
    def __init__(
        self,
        catalog_path=F.CATALOG_PATH,
        index_path=F.INDEX_PATH,
        features_path=F.FEATURES_PATH,
        embeddings_path=F.EMBEDDINGS_PATH,
        artifacts_path=F.ARTIFACTS_PATH,
        feedback_path="feedback.json",
        k_neighbors=K_NEIGHBORS,
        candidate_pool=CANDIDATE_POOL,
        n_clusters=N_CLUSTERS,
        kmeans_random_state=KMEANS_RANDOM_STATE,
        kmeans_n_init=KMEANS_N_INIT,
    ):
        self.catalog = pd.read_csv(catalog_path).reset_index(drop=True)
        self.index = pd.read_csv(index_path).reset_index(drop=True)
        self.features = np.asarray(np.load(features_path), dtype=np.float32)
        self.embeddings = np.asarray(np.load(embeddings_path), dtype=np.float32)
        self.art = joblib.load(artifacts_path)
        self.feedback = FeedbackStore(feedback_path)

        lengths = {len(self.catalog), len(self.features), len(self.embeddings)}
        if len(lengths) != 1:
            raise ValueError("Artifacts are out of sync; re-run features.py")

        self._idx_names_series = self.index["name"].fillna("").str.lower()
        self._cat_names = self.catalog["name"].fillna("").str.lower().to_numpy()
        self._idx_names = self._idx_names_series.to_numpy()
        self._cat_ids = self.catalog["universe_id"].to_numpy(dtype=np.int64)
        self._idx_ids = self.index["universe_id"].to_numpy(dtype=np.int64)
        self._catalog_id_set = set(self._cat_ids.tolist())
        self._cat_pos_by_id = {int(uid): i for i, uid in enumerate(self._cat_ids)}
        self._norms = np.linalg.norm(self.features, axis=1).astype(np.float64)
        self._rating = pd.to_numeric(self.catalog["rating"], errors="coerce").to_numpy()
        self._median_rating = float(np.nanmedian(self._rating))

        players = np.log1p(self.catalog["active_players"].astype(float))
        self._popularity_z = _zscore(players)

        # The k-NN index: exact cosine neighbours over the catalogue features.
        self.k_neighbors = max(1, int(k_neighbors))
        self.candidate_pool = max(1, int(candidate_pool))

        # KMeans is fitted lazily because constructing a recommender should not
        # pay for it when only the default k-NN strategy is used.
        self.n_clusters = max(1, min(int(n_clusters), len(self.features)))
        self.kmeans_random_state = int(kmeans_random_state)
        self.kmeans_n_init = max(1, int(kmeans_n_init))
        self._kmeans = None

        self._nn = NearestNeighbors(
            n_neighbors=min(self.candidate_pool, len(self.features)),
            metric="cosine",
            algorithm="brute",
        ).fit(self.features)

        # Per-process cache for feature vectors built on demand (favourites that
        # are not in the recommendation catalogue) and for lookups.
        self._vector_cache = {}
        self._resolve_cache = {}

    #### Lookup and search
    def search(self, query, n=10):
        """Games whose name contains every word of the query, most played first."""
        mask = pd.Series(True, index=self.index.index)
        for word in str(query).lower().split():
            mask &= self._idx_names_series.str.contains(word, regex=False)

        hits = self.index[mask]
        if hits.empty:
            return pd.DataFrame(columns=DISPLAY_COLUMNS + ["in_catalog"])

        hits = hits.sort_values("active_players", ascending=False).head(n)
        out = hits[DISPLAY_COLUMNS].reset_index(drop=True)
        out["in_catalog"] = hits["universe_id"].isin(self._catalog_id_set).to_numpy()
        return out.reset_index(drop=True)

    def nearest(self, item, k=8):
        """The ``k`` catalogue games closest to ``item`` (exact cosine k-NN)."""
        resolved = self._resolve(item)
        if resolved is None:
            return self._empty()

        vector = self._vector_for(resolved)[0].reshape(1, -1)
        k = max(1, min(int(k), len(self.features)))
        positions = self._nn.kneighbors(
            vector, n_neighbors=k, return_distance=False
        )[0]

        frame = self.catalog.iloc[positions][DISPLAY_COLUMNS].reset_index(drop=True)
        frame["similarity"] = self._cos_many(vector)[positions, 0]
        return frame

    def _resolve(self, item):
        """Find a game by name or universe_id.

        Returns ``dict`` with ``universe_id``, ``name``, ``catalog_pos`` (int or
        None) and ``index_pos`` (int or None), or ``None`` when unknown.
        """
        key = ("id", int(item)) if isinstance(item, (int, np.integer)) else (
            "name", " ".join(str(item).lower().split())
        )
        if key not in self._resolve_cache:
            self._resolve_cache[key] = (
                self._resolve_id(key[1]) if key[0] == "id"
                else self._resolve_name(key[1])
            )
        return self._resolve_cache[key]

    def _resolve_id(self, universe_id):
        universe_id = int(universe_id)
        catalog_pos = self._cat_pos_by_id.get(universe_id)
        index_hits = np.flatnonzero(self._idx_ids == universe_id)

        if index_hits.size:
            i = int(index_hits[0])
            return {
                "universe_id": universe_id,
                "name": str(self.index.at[i, "name"]),
                "catalog_pos": catalog_pos,
                "index_pos": i,
            }
        if catalog_pos is not None:
            return {
                "universe_id": universe_id,
                "name": str(self.catalog.at[catalog_pos, "name"]),
                "catalog_pos": catalog_pos,
                "index_pos": None,
            }
        return None

    def _resolve_name(self, query):
        for names, ids in (
            (self._cat_names, self._cat_ids),
            (self._idx_names, self._idx_ids),
        ):
            pos = np.flatnonzero(names == query)
            if len(pos):
                return self._resolve_id(int(ids[int(pos[0])]))

        # Fall back to a fuzzy-ish substring search: takes the most played hit.
        hits = self._idx_names_series.str.contains(query, regex=False).to_numpy()
        if hits.any():
            candidates = np.flatnonzero(hits)
            players = self.index["active_players"].to_numpy()[candidates]
            best = int(candidates[int(np.argmax(players))])
            return self._resolve_id(int(self._idx_ids[best]))
        return None

    def warm(self):
        """Load the sentence model up front.

        Building a vector for a game outside the recommendation pool needs the
        model; without this the first such like/dislike pays the ~15 s import
        in the middle of a click.  Safe to call repeatedly.
        """
        F.get_model(self.art.get("model_name", F.MODEL_NAME))
        return self

    def vector(self, item):
        """``(feature_vector, embedding)`` for any game we can find, or None."""
        resolved = self._resolve(item)
        return None if resolved is None else self._vector_for(resolved)

    def _vector_for(self, resolved):
        uid = resolved["universe_id"]
        if uid in self._vector_cache:
            return self._vector_cache[uid]

        if resolved["catalog_pos"] is not None:
            i = resolved["catalog_pos"]
            vectors = (self.features[i], self.embeddings[i])
        else:
            # A favourite that was filtered out of the catalogue: build its
            # vector from the full index row so it can still steer the profile.
            row = self.index.iloc[[resolved["index_pos"]]].copy()
            row["active_players_log"] = np.log1p(row["active_players"])
            row["total_visits_log"] = np.log1p(row["total_visits"])
            feature_rows, embedding_rows = F.transform(row, self.art, progress=False)
            vectors = (feature_rows[0], embedding_rows[0])

        self._vector_cache[uid] = vectors
        return vectors

    #### Scoring
    def _cos(self, vector):
        """Cosine similarity between one weighted feature vector and the catalogue."""
        vector = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            return np.zeros(len(self.features), dtype=np.float64)
        return (self.features @ vector).astype(np.float64) / (self._norms * norm + 1e-9)

    def _cos_many(self, vectors):
        """Cosine similarity from several query vectors to the whole catalogue."""
        vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        norms = np.linalg.norm(vectors, axis=1)
        norms[norms == 0] = 1.0
        return (self.features @ vectors.T).astype(np.float64) / (
            self._norms[:, None] * norms[None, :] + 1e-9
        )

    def _fit_kmeans(self):
        """Fit the KMeans retrieval model once, on unit-length feature rows."""
        if self._kmeans is None:
            self._kmeans = KMeans(
                n_clusters=self.n_clusters,
                n_init=self.kmeans_n_init,
                random_state=self.kmeans_random_state,
            ).fit(_unit_rows(self.features))
        return self._kmeans

    def _score_knn(self, liked_matrix, k_neighbors=None):
        """Return k-NN candidate positions and their relevance scores."""
        neighbours = self._nn.kneighbors(
            _unit_rows(liked_matrix),
            n_neighbors=min(self.candidate_pool, len(self.features)),
            return_distance=False,
        )
        candidates = np.unique(neighbours)

        k = max(1, min(int(k_neighbors or self.k_neighbors), liked_matrix.shape[0]))
        similarities = self._cos_many(liked_matrix)
        relevance = np.partition(similarities, -k, axis=1)[:, -k:].mean(axis=1)
        return relevance, candidates

    def _score_kmeans(self, liked_matrix, k_neighbors=None):
        """Score candidates against the centroids of the liked games' clusters."""
        model = self._fit_kmeans()

        # Out-of-catalogue likes have no cluster label, so assign every liked
        # vector to its nearest centroid explicitly.
        liked_clusters = np.unique(model.predict(_unit_rows(liked_matrix)))
        centroids = model.cluster_centers_[liked_clusters]

        similarities = self._cos_many(centroids)
        k = max(1, min(int(k_neighbors or self.k_neighbors), len(liked_clusters)))
        relevance = np.partition(similarities, -k, axis=1)[:, -k:].mean(axis=1)

        pool = min(self.candidate_pool, len(self.features))
        candidates = np.argsort(-relevance)[:pool]
        return relevance, candidates

    def _gather(self, items):
        """Resolve a mixed list of names/ids into positions and vectors."""
        found, missing = [], []
        for item in items:
            resolved = self._resolve(item)
            if resolved is None:
                missing.append(item)
                continue
            feature, embedding = self._vector_for(resolved)
            found.append({**resolved, "vector": feature, "embedding": embedding})
        return found, missing

    def recommend(
        self,
        liked_games=(),
        n=10,
        dislikes=(),
        diversity=0.30,
        novelty_slots=None,
        dislike_weight=0.5,
        popularity_bias=0.06,
        min_similarity=0.15,
        min_share=0.35,
        use_saved=True,
        fallback=True,
        seed=None,
        shuffle_jitter=0.15,
        k_neighbors=None,
        method="knn",
    ):
        """Recommend games for a user.

        ``liked_games``: names and/or universe ids.  When empty and
        ``use_saved`` is true, previously saved likes are used; when there are
        none of those either, a diverse set of popular games is returned.

        ``method``: ``"knn"`` (default) scores candidates by their mean cosine
        to the ``k_neighbors`` closest liked games and only scores catalogue
        neighbours of those likes.  ``"kmeans"`` scores every game against the
        centroids of the KMeans clusters containing the likes; there,
        ``k_neighbors`` is the number of liked clusters blended into a score.
        Both methods share the same MMR/novelty re-ranking.

        ``seed``: when given, slightly perturbs the ranking so repeated
        refreshes surface different (but still relevant) games.

        Returns ``(recommendations, not_found)``.
        """
        liked_items = list(liked_games)
        if not liked_items and use_saved:
            liked_items = [e["universe_id"] for e in self.feedback.entries("likes")]

        disliked_items = list(dislikes)
        if use_saved:
            disliked_items += [e["universe_id"] for e in self.feedback.entries("dislikes")]

        liked, not_found = self._gather(liked_items)
        if not liked:
            if not fallback:
                return self._empty(), not_found
            return self.fallback(n=n, use_saved=use_saved, seed=seed), not_found

        # Deduplicate, keeping first-seen order.
        liked = list({e["universe_id"]: e for e in liked}.values())

        liked_pos = [e["catalog_pos"] for e in liked if e["catalog_pos"] is not None]
        liked_matrix = np.vstack([e["vector"] for e in liked])
        liked_embeddings = np.vstack([e["embedding"] for e in liked])

        # 1-2. Retrieval and scoring.  This is the only stage that differs
        #      between methods; the re-ranking below is shared.
        if method == "knn":
            relevance, candidates = self._score_knn(liked_matrix, k_neighbors)
        elif method == "kmeans":
            relevance, candidates = self._score_kmeans(liked_matrix, k_neighbors)
        else:
            raise ValueError(f"Unknown recommendation method: {method!r}")

        scores = np.full(len(self.features), -np.inf, dtype=np.float64)
        scores[candidates] = relevance[candidates]

        # Relevance floor: a popular game still has to be about the same thing.
        top_score = float(np.max(relevance))
        floor = max(min_similarity, min_share * top_score)
        scores[relevance < floor] = -np.inf

        # Hide the games the user already likes, and anything they disliked.
        blocked = set(liked_pos)
        disliked, _ = self._gather(disliked_items)
        blocked.update(
            e["catalog_pos"] for e in disliked if e["catalog_pos"] is not None
        )
        scores[list(blocked)] = -np.inf

        if disliked:
            disliked_profile = np.mean([e["vector"] for e in disliked], axis=0)
            scores = scores - dislike_weight * np.maximum(self._cos(disliked_profile), 0.0)

        # Mild quality prior so the list is not all 20-player games, without
        # drowning out the long tail (MMR + novelty slots keep it varied).
        scores = scores + popularity_bias * self._popularity_z

        if not np.isfinite(scores).any():  # nothing cleared the floor
            scores = relevance.copy()
            scores[list(blocked)] = -np.inf

        if seed is not None:
            # Shuffle within the relevant set: enough to swap near-ties and
            # reshape the MMR chain, not enough to surface poor matches.
            rng = np.random.default_rng(int(seed))
            scores = scores + shuffle_jitter * rng.standard_normal(len(scores))

        selected = self._mmr(scores, max(n, 1), diversity)
        novelty = self._novelty_picks(
            scores, liked_embeddings, selected, n, novelty_slots
        )

        normal = [i for i in selected if i not in novelty]
        chosen = [int(i) for i in self._spread_novelty(normal, novelty, n)]

        recs = self.catalog.iloc[chosen][DISPLAY_COLUMNS].reset_index(drop=True)
        recs["similarity"] = relevance[chosen]
        recs["reason"] = self._reasons(chosen, liked, liked_embeddings, set(novelty))
        return recs, not_found

    def _mmr(self, scores, n, diversity):
        """Maximal marginal relevance: relevant, then progressively less samey."""
        finite = np.isfinite(scores)
        if not finite.any():
            return []

        lam = float(np.clip(1.0 - diversity, 0.0, 1.0))
        selected = []
        for _ in range(min(n, int(finite.sum()))):
            if selected:
                redundancy = np.max(
                    self.embeddings @ self.embeddings[selected].T, axis=1
                )
                candidate_scores = lam * scores - (1.0 - lam) * redundancy
            else:
                candidate_scores = scores.copy()

            if selected:
                candidate_scores[selected] = -np.inf
            pick = int(np.argmax(candidate_scores))
            if not np.isfinite(candidate_scores[pick]):
                break
            selected.append(pick)
        return selected

    def _novelty_picks(self, scores, liked_embeddings, selected, n, novelty_slots):
        """Take a couple of high-quality games that are *not* clones of a liked game."""
        if novelty_slots is None:
            novelty_slots = 2 if n >= 8 else (1 if n >= 4 else 0)
        novelty_slots = int(min(novelty_slots, max(0, n - 2), max(0, len(selected) - 1)))
        if novelty_slots <= 0:
            return []

        order = np.argsort(-scores)
        order = order[np.isfinite(scores[order])][: max(400, 40 * n)]
        pool = [int(i) for i in order if i not in selected]
        if len(pool) < novelty_slots:
            return []

        pool = np.asarray(pool, dtype=np.int64)
        pool_scores = scores[pool]
        finite = np.isfinite(pool_scores)
        pool, pool_scores = pool[finite], pool_scores[finite]
        if len(pool) < novelty_slots:
            return []

        keep = pool_scores >= max(
            float(np.quantile(pool_scores, 0.50)), 0.55 * float(np.max(pool_scores))
        )
        keep &= self._rating[pool] >= self._median_rating
        pool, pool_scores = pool[keep], pool_scores[keep]
        if len(pool) < novelty_slots:
            return []

        # novelty = distance from the closest game the user already likes
        similarity_to_liked = np.max(
            self.embeddings[pool] @ liked_embeddings.T, axis=1
        )
        novelty = 1.0 - similarity_to_liked
        order = np.argsort(-(novelty + 0.0001 * pool_scores))
        return [int(i) for i in pool[order[:novelty_slots]]]

    @staticmethod
    def _spread_novelty(normal, novelty, n):
        """Place novelty picks evenly after slot one instead of at the end."""
        normal = list(normal)[: max(0, n)]
        novelty = list(novelty)[: max(0, n - 1)]
        normal = normal[: max(0, n - len(novelty))]
        total = len(normal) + len(novelty)
        if not novelty:
            return normal
        if not normal:
            return novelty[:total]

        count = len(novelty)
        positions = []
        for j in range(1, count + 1):
            pos = int(j * total / (count + 1) + 0.5)
            pos = max(1, min(total - 1, pos))
            while pos in positions:
                pos += 1
                if pos >= total:
                    pos = 1
                    while pos in positions:
                        pos += 1
            positions.append(pos)
        positions = set(positions)

        merged = []
        normals = iter(normal)
        novels = iter(novelty)
        for index in range(total):
            merged.append(next(novels) if index in positions else next(normals))
        return merged

    def _reasons(self, chosen, liked, liked_embeddings, novelty_positions):
        names = [e["name"] for e in liked]
        reasons = []
        for position in chosen:
            if position in novelty_positions:
                reasons.append("new direction")
                continue
            similarity = self.embeddings[position] @ liked_embeddings.T
            reasons.append(f"like {names[int(np.argmax(similarity))]}")
        return reasons

    #### Cold-start fallback
    def fallback(self, n=10, use_saved=True, seed=None, jitter=0.55,
                 randomize=False):
        """Diverse picks when we know nothing about the user.

        By default this ranks games by popularity and rating.  ``randomize``
        shuffles within each genre/tag bucket instead, which the "Surprise me"
        button uses to surface genuinely random games from the catalogue.
        ``seed`` makes either mode reproducible between refreshes.
        """
        excluded = self.feedback.ids("dislikes") if use_saved else set()
        frame = self.catalog[~self.catalog["universe_id"].isin(excluded)]
        if frame.empty:
            return self._empty()

        rng = np.random.default_rng(int(seed)) if seed is not None else None
        tag_cells = (
            frame["tags"] if "tags" in frame.columns
            else F.add_custom_tags(frame).map("|".join)
        )
        buckets = np.array([
            self._bucket(tag, genre)
            for tag, genre in zip(tag_cells, frame["genre"])
        ])

        if randomize:
            if rng is None:
                rng = np.random.default_rng()
            by_bucket = {}
            for i in range(len(frame)):
                by_bucket.setdefault(buckets[i], []).append(i)
            for items in by_bucket.values():
                rng.shuffle(items)
            bucket_order = list(by_bucket)
            rng.shuffle(bucket_order)
            prefix = "surprise"
        else:
            quality = _zscore(np.log1p(frame["active_players"].astype(float)))
            quality = quality + 0.6 * _zscore(frame["rating"].astype(float))
            if rng is not None:
                quality = quality + jitter * rng.normal(0, 1, len(frame))

            # Round-robin across genres/tags, best game first inside each bucket.
            by_bucket = {}
            for i in np.argsort(-quality.to_numpy()):
                by_bucket.setdefault(buckets[i], []).append(i)
            bucket_order = self._bucket_order(by_bucket, quality, rng)
            prefix = "popular"

        picks, reason = self._round_robin(by_bucket, bucket_order, n, prefix)
        recs = frame.iloc[picks][DISPLAY_COLUMNS].reset_index(drop=True)
        recs["similarity"] = np.nan
        recs["reason"] = reason
        return recs

    @staticmethod
    def _bucket(tag_cell, genre):
        tags = [t for t in str(tag_cell).split("|") if t and t != "nan"]
        return tags[0] if tags else str(genre).lower()

    @staticmethod
    def _bucket_order(by_bucket, quality, rng):
        def score(bucket):
            base = -float(quality.iloc[by_bucket[bucket][0]])
            return base - 0.9 * float(rng.normal()) if rng is not None else base

        return sorted(by_bucket, key=score)

    @staticmethod
    def _round_robin(by_bucket, bucket_order, n, prefix="popular"):
        picks, reason = [], []
        for depth in range(max(len(by_bucket), n)):
            for bucket in bucket_order:
                items = by_bucket[bucket]
                if depth < len(items) and len(picks) < n:
                    picks.append(int(items[depth]))
                    label = bucket if bucket not in ("all", "unknown") else None
                    reason.append(
                        f"{prefix} {label} game" if label else f"{prefix} game"
                    )
        return picks, reason

    #### Feedback
    def _entry(self, item):
        resolved = self._resolve(item)
        if resolved is None:
            raise KeyError(f"Could not find {item!r}")
        return resolved

    def add_like(self, item):
        resolved = self._entry(item)
        self.feedback.add("likes", resolved["universe_id"], resolved["name"])
        return resolved

    def add_dislike(self, item):
        resolved = self._entry(item)
        self.feedback.add("dislikes", resolved["universe_id"], resolved["name"])
        return resolved

    def remove_like(self, item):
        resolved = self._entry(item)
        return self.feedback.remove("likes", resolved["universe_id"])

    def remove_dislike(self, item):
        resolved = self._entry(item)
        return self.feedback.remove("dislikes", resolved["universe_id"])

    @staticmethod
    def _empty():
        return pd.DataFrame(
            columns=DISPLAY_COLUMNS + ["similarity", "reason"]
        )
