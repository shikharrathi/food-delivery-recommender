"""
Food Delivery Recommendation System
Content-based restaurant recommender using cosine similarity.

Pipeline: data generation -> preprocessing -> EDA -> feature engineering -> recommendation
Requires: pip install pandas numpy scikit-learn
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

RANDOM_STATE = 42
NUMERIC_WEIGHT = 0.5  # cuisine match matters more than numeric attributes


def generate_sample_data(n=60, seed=RANDOM_STATE):
    """Create a synthetic restaurant dataset (swap with a real CSV if you have one)."""
    rng = np.random.default_rng(seed)
    cuisines = ["Indian", "Chinese", "Italian", "Mexican", "Thai",
                "Continental", "Fast Food", "Desserts", "Japanese", "Mughlai"]
    rows = []
    for i in range(1, n + 1):
        k = rng.integers(1, 4)
        chosen = rng.choice(cuisines, size=k, replace=False)
        rows.append({
            "restaurant": f"Restaurant {i:03d}",
            "cuisines": ", ".join(chosen),
            "price_for_two": int(rng.choice([150, 250, 400, 600, 900, 1200])),
            "rating": round(float(rng.uniform(2.5, 4.9)), 1),
            "delivery_time_min": int(rng.integers(20, 55)),
            "distance_km": round(float(rng.uniform(0.5, 8)), 1),
        })
    df = pd.DataFrame(rows)
    # Inject messy data so the cleaning step has something to do
    df.loc[rng.choice(n, 3, replace=False), "rating"] = np.nan
    df.loc[rng.choice(n, 2, replace=False), "cuisines"] = None
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)  # duplicate row
    return df


def preprocess(df):
    """Remove duplicates, handle missing values, parse cuisine lists."""
    df = df.drop_duplicates(subset="restaurant").copy()
    df["cuisines"] = df["cuisines"].fillna("Unknown")
    df["rating"] = df["rating"].fillna(df["rating"].median())
    df["cuisine_list"] = (
        df["cuisines"].str.split(",")
        .apply(lambda xs: [x.strip().lower() for x in xs])
    )
    return df.reset_index(drop=True)


def eda(df):
    """Quick exploratory analysis printed to console."""
    print("Shape after cleaning:", df.shape)
    print("\nNumeric summary:")
    print(df[["price_for_two", "rating", "delivery_time_min", "distance_km"]]
          .describe().round(2))
    print("\nTop 5 cuisines:")
    all_cuisines = pd.Series([c for lst in df["cuisine_list"] for c in lst])
    print(all_cuisines.value_counts().head(5))
    print("\nCorrelation with rating:")
    print(df[["price_for_two", "delivery_time_min", "distance_km", "rating"]]
          .corr()["rating"].round(2))


def build_features(df):
    """Multi-hot cuisine encoding + scaled numeric features, combined into one matrix."""
    cv = CountVectorizer(analyzer=lambda x: x, binary=True)
    cuisine_matrix = cv.fit_transform(df["cuisine_list"]).toarray().astype(float)

    numeric = df[["price_for_two", "rating", "delivery_time_min", "distance_km"]].astype(float)
    numeric_scaled = MinMaxScaler().fit_transform(numeric) * NUMERIC_WEIGHT

    features = np.hstack([cuisine_matrix, numeric_scaled])
    return features, cv.get_feature_names_out()


def recommend(df, features, liked, top_n=5, max_time=None, max_price=None):
    """
    Build a taste profile from liked restaurants (average of their vectors),
    then rank all other restaurants by cosine similarity to that profile.
    """
    positions = df.index[df["restaurant"].isin(liked)].to_numpy()
    if len(positions) == 0:
        raise ValueError("None of the liked restaurants were found in the data.")

    profile = features[positions].mean(axis=0).reshape(1, -1)
    scores = cosine_similarity(profile, features).ravel()

    results = df.assign(score=scores)
    results = results[~results["restaurant"].isin(liked)]
    if max_time is not None:
        results = results[results["delivery_time_min"] <= max_time]
    if max_price is not None:
        results = results[results["price_for_two"] <= max_price]

    cols = ["restaurant", "cuisines", "rating", "delivery_time_min", "price_for_two", "score"]
    return results.sort_values("score", ascending=False).head(top_n)[cols].round(3)


if __name__ == "__main__":
    raw = generate_sample_data()
    print(f"Raw rows: {len(raw)} | Missing values: {int(raw.isna().sum().sum())}")

    df = preprocess(raw)
    eda(df)

    features, vocab = build_features(df)
    print(f"\nFeature matrix: {features.shape} (cuisines: {len(vocab)} + numeric: 4)")

    liked = ["Restaurant 003", "Restaurant 017"]
    print(f"\nTop recommendations because you liked {liked}:")
    print(recommend(df, features, liked, top_n=5, max_time=45))
