"""Feature engineering for the Roblox game recommender.

Artifacts produced (run ``python features.py`` to rebuild them):
    games_index.csv         every game, used to look up a user's favourites
    games_clean.csv         the cleaned catalogue recommendations come from
    game_embeddings.npy     sentence embedding per catalogue game
    features.npy            full weighted feature matrix per catalogue game
    artifacts.joblib        encoder/scaler/tag binarizer + model name + weights
"""
from __future__ import annotations

import re
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler

RAW_PATH = "roblox_games.csv"
CATALOG_PATH = "games_clean.csv"
INDEX_PATH = "games_index.csv"
FEATURES_PATH = "features.npy"
EMBEDDINGS_PATH = "game_embeddings.npy"
ARTIFACTS_PATH = "artifacts.joblib"


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_DESCRIPTION_CHARS = 900
MAX_INDEX_DESCRIPTION_CHARS = 1200

CATEGORICAL_COLUMNS = ["genre", "maturity_level", "vc_enabled"]
NUMERIC_COLUMNS = ["active_players_log", "total_visits_log", "rating"]

# Relative weight of each block in the final similarity.  Similarity is a
# weighted sum of per-block cosine similarities (each block is row-normalised
# before it is concatenated), so these numbers are directly interpretable.
WEIGHTS = {
    "semantic": 1.20, # sentence embedding of name + description
    "category": 0.35, # genre / maturity / voice chat (one-hot)
    "tags": 0.55, # gameplay keywords mined from name + description
    "numeric": 0.25, # popularity / rating (standardised)
}

CUSTOM_GENRES = {
    "tycoon": ["tycoon", "factory", "simulator", "incremental"],
    "obby": ["obby", "obstacle", "parkour", "tower"],
    "horror": ["horror", "scary", "zombie", "creepy"],
    "pets": ["pet", "hatch", "egg", "rng"],
    "roleplay": ["roleplay", "role-play", "hangout", "story"],
    "shooter": ["shooter", "fps", "gun", "pvp", "battle royale", "combat"],
    "racing": ["racing", "race", "drift", "car"],
    "anime": ["anime", "manga", "weeb"],
    "escape": ["escape", "backrooms", "puzzle"],
    "survival": ["survival", "survive", "apocalypse"],
}

#### Tagging

def make_pattern(keywords):
    """Build a word-boundary regex; a trailing '*' makes a prefix match."""
    parts = []
    for k in keywords:
        if k.endswith("*"):
            parts.append(re.escape(k[:-1]) + r"\w*")
        else:
            parts.append(re.escape(k) + "s?")
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b")

TAG_PATTERNS = {tag: make_pattern(kws) for tag, kws in CUSTOM_GENRES.items()}

def assign_tags(text):
    text = str(text).lower()
    return [tag for tag, pattern in TAG_PATTERNS.items() if pattern.search(text)]

def add_custom_tags(df):
    text = (df["name"].fillna("") + " " + df["description"].fillna("")).astype(str)
    return text.str.lower().apply(assign_tags)

def game_text(df):
    """The text that gets embedded: name first, then a trimmed description."""
    name = df["name"].fillna("").astype(str).str.strip()
    desc = (
        df["description"]
        .fillna("")
        .astype(str)
        .str.slice(0, MAX_DESCRIPTION_CHARS)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return (name + ". " + desc).str.rstrip(". ").str.strip()


#### Loading / cleaning

def read_raw(path=RAW_PATH):
    """Load the full export: freshest row per universe_id."""
    df = pd.read_csv(path, low_memory=False)
    df["updated"] = pd.to_datetime(df["updated"], errors="coerce", utc=True)
    df = df.sort_values("updated", ascending=False, kind="stable")
    return df.drop_duplicates("universe_id").reset_index(drop=True)


def _frame(raw):
    return (read_raw() if raw is None else raw).copy()


def _numeric(df, columns):
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def _categoricals(df):
    for column in CATEGORICAL_COLUMNS:
        df[column] = df[column].fillna("Unknown").astype(str)
    return df


def build_index(raw=None):
    """Every game we can recognise, including ones filtered out of the catalogue."""
    df = _frame(raw).dropna(subset=["universe_id", "name"])
    df["name"] = df["name"].astype(str).str.strip()
    df = df[df["name"].ne("") & ~df["name"].str.lower().eq("[title unavailable]")]
    df = _categoricals(df)
    df["universe_id"] = df["universe_id"].astype("int64")
    df["description"] = (
        df["description"].fillna("").astype(str).str.slice(0, MAX_INDEX_DESCRIPTION_CHARS)
    )
    df = _numeric(df, ["active_players", "total_visits", "rating"])
    df[["active_players", "total_visits"]] = (
        df[["active_players", "total_visits"]].fillna(0)
    )
    columns = [
        "universe_id", "name", "creator", "genre", "maturity_level", "vc_enabled",
        "active_players", "total_visits", "rating", "description",
    ]
    return df[columns].reset_index(drop=True)


def build_catalog(raw=None):
    """The recommendation pool: accurate numbers, active, well-rated, recent."""
    numeric = [
        "active_players", "total_visits", "server_size",
        "favorites", "up_votes", "down_votes", "rating",
    ]
    df = _numeric(_frame(raw), numeric)
    df = df[(df[numeric] >= 0).all(axis=1)].dropna()
    df = df.dropna(subset=["universe_id", "name", "genre"])
    df = df.drop_duplicates("universe_id")

    two_years_ago = pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=2)
    df = df[df["updated"].notna() & (df["updated"] >= two_years_ago)]
    df = df[(df["active_players"] >= 10) & (df["rating"] >= 60)]

    df = df.drop(columns=["up_votes", "down_votes", "favorites"], errors="ignore")
    df["universe_id"] = df["universe_id"].astype("int64")
    df["name"] = df["name"].astype(str).str.strip()
    df["description"] = df["description"].fillna("").astype(str)
    df = _categoricals(df)

    df["active_players_log"] = np.log1p(df["active_players"])
    df["total_visits_log"] = np.log1p(df["total_visits"])
    return df.reset_index(drop=True)


#### Model

_MODEL = None

def get_model(name=MODEL_NAME):
    """Load the sentence transformer once per process (slow import)."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(name)
    return _MODEL

def _unit(x):
    """Row-normalise; empty rows stay empty."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms

def fit(catalog, model_name=MODEL_NAME, weights=WEIGHTS):
    """Fit the categorical/numeric encoders on the catalogue."""
    catalog = catalog.copy()
    catalog["custom_tags"] = add_custom_tags(catalog)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(catalog[CATEGORICAL_COLUMNS].astype(str))

    scaler = StandardScaler().fit(catalog[NUMERIC_COLUMNS].astype(np.float64))
    mlb = MultiLabelBinarizer(classes=list(CUSTOM_GENRES))
    mlb.fit(catalog["custom_tags"])

    rating = pd.to_numeric(catalog["rating"], errors="coerce")
    return {
        "model_name": model_name,
        "weights": dict(weights),
        "encoder": encoder,
        "scaler": scaler,
        "mlb": mlb,
        "rating_fill": float(rating.median()) if rating.notna().any() else 0.0,
        "catalog_size": int(len(catalog)),
    }

def transform(df, art, batch_size=64, progress=True):
    """Embed any frame that has the raw columns (works for games outside the catalogue).

    Returns ``(features, embeddings)``: the weighted block matrix used for
    scoring, and the raw embedding block used for diversity/novelty checks.
    """
    weights = art["weights"]
    model = art.get("model") or get_model(art.get("model_name", MODEL_NAME))

    embeddings = model.encode(
        game_text(df).tolist(),
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=progress,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    cats = df[CATEGORICAL_COLUMNS].fillna("Unknown").astype(str)
    category_block = _unit(art["encoder"].transform(cats))

    tag_block = _unit(art["mlb"].transform(add_custom_tags(df)))

    numeric = df[NUMERIC_COLUMNS].astype(np.float64).copy()
    numeric["rating"] = numeric["rating"].fillna(art["rating_fill"])
    numeric["active_players_log"] = numeric["active_players_log"].fillna(0.0)
    numeric["total_visits_log"] = numeric["total_visits_log"].fillna(0.0)
    numeric_block = _unit(art["scaler"].transform(numeric))

    features = np.hstack([
        _unit(embeddings) * weights["semantic"],
        category_block * weights["category"],
        tag_block * weights["tags"],
        numeric_block * weights["numeric"],
    ]).astype(np.float32)

    return features, embeddings

def save(art, catalog, index, features, embeddings):
    joblib.dump({k: v for k, v in art.items() if k != "model"}, ARTIFACTS_PATH)
    np.save(FEATURES_PATH, features)
    np.save(EMBEDDINGS_PATH, embeddings)

    catalog_out = catalog[["universe_id", "name", "genre", "active_players", "rating"]].copy()
    # Keep the mined gameplay tags so cold-start picks can bucket by theme
    # without re-reading the descriptions.
    catalog_out["tags"] = add_custom_tags(catalog).map("|".join).to_numpy()
    catalog_out.to_csv(CATALOG_PATH, index=False)
    index.to_csv(INDEX_PATH, index=False)

#### Loading artifacts

def load():
    """Reload the saved artifacts (the model itself stays lazy)."""
    return joblib.load(ARTIFACTS_PATH)

def build_all(raw_path=RAW_PATH, verbose=True):
    """Full rebuild: index, catalogue, embeddings, feature matrix, artifacts."""
    started = time.time()
    raw = read_raw(raw_path)
    if verbose:
        print(f"Raw games: {len(raw):,}  ({time.time() - started:.1f}s)")

    index = build_index(raw)
    if verbose:
        print(f"Search index: {len(index):,} games")

    catalog = build_catalog(raw)
    if verbose:
        print(f"Recommendation catalogue: {len(catalog):,} games")

    art = fit(catalog)
    if verbose:
        print(f"Embedding with {art['model_name']} ...")

    features, embeddings = transform(catalog, art)
    save(art, catalog, index, features, embeddings)

    if verbose:
        print(f"Feature matrix: {features.shape}  embeddings: {embeddings.shape}")
        print(f"Done in {time.time() - started:.1f}s -> {FEATURES_PATH}")
    return art, catalog, index, features, embeddings

if __name__ == "__main__":
    build_all()
