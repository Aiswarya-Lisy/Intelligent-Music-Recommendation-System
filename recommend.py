
import pandas as pd
import numpy as np
import re
import unicodedata

from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix


# ==========================================
# 1. SONG NAME NORMALIZATION
# ==========================================

def normalize_song_name(name):
    """Normalize song names for reliable matching."""

    name = unicodedata.normalize("NFKC", str(name))
    name = name.replace("\ufeff", "")
    name = name.replace("\u200b", "")
    name = name.replace("\xa0", " ")
    name = re.sub(r"\s+", " ", name)

    return name.strip().casefold()


# ==========================================
# 2. LOAD AND VALIDATE DATA
# ==========================================

DATA_PATH = "datasets/listening_data.csv"

try:
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
except FileNotFoundError:
    raise SystemExit(
        f"Dataset not found: {DATA_PATH}\n"
        "Check your project directory and file path."
    )

required_columns = [
    "user_id",
    "track_name",
    "artist_name",
    "listen_count"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise SystemExit(
        f"Missing required columns: {missing_columns}"
    )

df = df.dropna(subset=required_columns).copy()

df["track_name"] = df["track_name"].astype(str).str.strip()
df["artist_name"] = df["artist_name"].astype(str).str.strip()

df["listen_count"] = pd.to_numeric(
    df["listen_count"], errors="coerce"
)

df = df.dropna(subset=["listen_count"])
df = df[df["listen_count"] >= 0].copy()

df = df[
    (df["track_name"] != "") &
    (df["artist_name"] != "")
].copy()

if df.empty:
    raise SystemExit("No valid listening records found.")


# ==========================================
# 3. CREATE SONG LABELS
# ==========================================

df["song"] = (
    df["track_name"] + " - " + df["artist_name"]
)

# Aggregate repeated records for the same user and song.
df = (
    df.groupby(["user_id", "song"], as_index=False)
    ["listen_count"]
    .sum()
)

print("Dataset loaded successfully.")
print("Listening records:", len(df))
print("Unique users:", df["user_id"].nunique())
print("Unique songs:", df["song"].nunique())


# ==========================================
# 4. CREATE USER-SONG MATRIX
# ==========================================

user_song_matrix = df.pivot(
    index="user_id",
    columns="song",
    values="listen_count"
).fillna(0)

# Remove songs with no listening activity.
user_song_matrix = user_song_matrix.loc[
    :, user_song_matrix.sum(axis=0) > 0
]

if user_song_matrix.shape[1] < 2:
    raise SystemExit(
        "At least two songs with listening activity are required."
    )

song_names = user_song_matrix.columns.tolist()

# Each row represents a song; each column represents a user.
song_user_matrix = csr_matrix(
    user_song_matrix.T.to_numpy(dtype=np.float64)
)

print("\nNumber of users:", user_song_matrix.shape[0])
print("Number of songs:", user_song_matrix.shape[1])


# ==========================================
# 5. DIAGNOSE IDENTICAL LISTENING PATTERNS
# ==========================================

song_vectors = user_song_matrix.T

duplicate_count = song_vectors.duplicated().sum()

print(
    "Songs with identical listening patterns:",
    duplicate_count
)

if duplicate_count:
    print(
        "Identical listening patterns can produce "
        "100% cosine similarity."
    )


# ==========================================
# 6. TRAIN K-NN MODEL
# ==========================================

knn_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

knn_model.fit(song_user_matrix)

print("\nK-NN model trained successfully.")


# ==========================================
# 7. RECOMMEND SONGS
# ==========================================

def recommend_songs(
    song_name,
    number_of_recommendations=5,
    min_similarity=0.0,
    min_listeners=3
):
    """
    Recommend songs using cosine similarity.

    Songs with too few listeners are excluded from
    recommendations. The target song also needs
    sufficient listener data for a reliable result.
    """

    if (
        not isinstance(number_of_recommendations, int)
        or isinstance(number_of_recommendations, bool)
        or number_of_recommendations < 1
    ):
        raise ValueError(
            "number_of_recommendations must be a positive integer."
        )

    if not 0 <= min_similarity <= 100:
        raise ValueError(
            "min_similarity must be between 0 and 100."
        )

    if not isinstance(min_listeners, int) or min_listeners < 1:
        raise ValueError("min_listeners must be at least 1.")

    normalized_input = normalize_song_name(song_name)

    # Find an exact normalized match.
    matches = [
        (index, song)
        for index, song in enumerate(song_names)
        if normalize_song_name(song) == normalized_input
    ]

    if not matches:
        print(f"\nSong not found: {song_name}")
        print("Possible matches:")

        partial_matches = [
            song for song in song_names
            if normalized_input in normalize_song_name(song)
        ]

        for song in partial_matches[:10]:
            print(" -", song)

        if not partial_matches:
            print("No similar song names found.")

        return []

    song_index, selected_song = matches[0]

    # Count distinct listeners for the selected song.
    selected_vector = user_song_matrix[selected_song]
    target_listener_count = int(
        (selected_vector > 0).sum()
    )

    print(f"\nSelected song: {selected_song}")
    print("Distinct listeners:", target_listener_count)

    # Warn and stop if the target has insufficient data.
    if target_listener_count < min_listeners:
        print(
            f"Warning: This song has fewer than "
            f"{min_listeners} distinct listeners."
        )
        print(
            "Reliable collaborative recommendations "
            "cannot be generated for this song."
        )
        return []

    # Calculate distances from the selected song to all songs.
    distances, indices = knn_model.kneighbors(
        song_user_matrix[song_index],
        n_neighbors=len(song_names)
    )

    recommendations = []

    for distance, index in zip(distances[0], indices[0]):

        # Exclude the selected song itself.
        if index == song_index:
            continue

        recommended_song = song_names[index]

        # Exclude songs with insufficient listener data.
        recommended_vector = user_song_matrix[recommended_song]

        listener_count = int(
            (recommended_vector > 0).sum()
        )

        if listener_count < min_listeners:
            continue

        # Convert cosine distance to cosine similarity.
        similarity = float(
            np.clip(1.0 - distance, 0.0, 1.0)
        )

        similarity_percent = similarity * 100

        if similarity_percent < min_similarity:
            continue

        recommendations.append({
            "song": recommended_song,
            "similarity": round(similarity_percent, 2),
            "listeners": listener_count
        })

    recommendations.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return recommendations[:number_of_recommendations]


# ==========================================
# 8. OPTIONAL SONG SEARCH
# ==========================================

def search_songs(query, limit=10):
    """Find songs by partial title or artist name."""

    normalized_query = normalize_song_name(query)

    if not normalized_query:
        return []

    return [
        song for song in song_names
        if normalized_query in normalize_song_name(song)
    ][:limit]


# ==========================================
# 9. DEBUG LISTENING PATTERNS
# ==========================================

def debug_song_patterns(song_name, recommendations):
    """Compare the target song with recommendations."""

    normalized_input = normalize_song_name(song_name)

    matches = [
        song for song in song_names
        if normalize_song_name(song) == normalized_input
    ]

    if not matches:
        return

    target_song = matches[0]
    target_vector = user_song_matrix[target_song]

    print("\n" + "=" * 45)
    print("LISTENING PATTERN DIAGNOSTICS")
    print("=" * 45)

    print("Target song:", target_song)
    print(
        "Target listeners:",
        int((target_vector > 0).sum())
    )

    target_users = set(
        target_vector[target_vector > 0].index
    )

    for item in recommendations:
        recommended_song = item["song"]
        recommended_vector = user_song_matrix[recommended_song]

        same_pattern = np.array_equal(
            target_vector.to_numpy(),
            recommended_vector.to_numpy()
        )

        recommended_users = set(
            recommended_vector[recommended_vector > 0].index
        )

        print("\nSong:", recommended_song)
        print("Similarity:", item["similarity"], "%")
        print(
            "Distinct listeners:",
            len(recommended_users)
        )
        print("Identical listening counts:", same_pattern)
        print(
            "Same listening users:",
            target_users == recommended_users
        )


# ==========================================
# 10. RUN THE PROGRAM
# ==========================================

if __name__ == "__main__":


    print("\n" + "=" * 45)
    print("      MUSIC RECOMMENDATION SYSTEM")
    print("=" * 45)

    song_to_search = input(
        "\nEnter a song name: "
    ).strip()

    results = recommend_songs(
        song_to_search,
        number_of_recommendations=5,
        min_similarity=0,
        min_listeners=3
    )

    if results:
        print("\nRecommended songs:")

        for number, item in enumerate(results, start=1):
            print(
                f"\n{number}. {item['song']}"
                f"\n   Similarity: {item['similarity']:.2f}%"
                f"\n   Distinct listeners: {item['listeners']}"
            )

        debug_song_patterns(song_to_search, results)

    else:
        print(
            "\nNo reliable recommendations available."
            "\nTry a song with more listening history."
        )


def get_collaborative_recommendations(
    song_name,
    number_of_recommendations=10
):
    return recommend_songs(
        song_name,
        number_of_recommendations=number_of_recommendations,
        min_similarity=0,
        min_listeners=3
    )