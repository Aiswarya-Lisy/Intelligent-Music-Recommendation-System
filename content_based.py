
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load required Spotify columns
file_path = "datasets/spotify_metadata/songs.csv"

columns = [
    "id",
    "name",
    "artists",
    "genre",
    "niche_genres",
    "danceability",
    "energy",
    "tempo",
    "valence",
    "acousticness",
    "instrumentalness"
]

songs = pd.read_csv(file_path, usecols=columns)

# Remove songs without title or artist
songs = songs.dropna(subset=["name", "artists"])


# Handle missing genre information
songs["genre"] = songs["genre"].fillna("")
songs["niche_genres"] = songs["niche_genres"].fillna("")

print("Spotify dataset loaded successfully!")
print("Total songs:", len(songs))

print("\nDataset columns:")
print(songs.columns.tolist())

print("\nSample songs:")
print(songs[["name", "artists", "genre"]].head(10))

print("\nMissing values:")
print(songs.isnull().sum())


import json

# Convert artist and niche genre lists into readable text
def extract_list(value):
    try:
        result = json.loads(value)
        if isinstance(result, list):
            return " ".join(str(item) for item in result)
        return str(result)
    except (ValueError, TypeError):
        return str(value)


# Prepare artist information
songs["artist_text"] = songs["artists"].apply(extract_list)

# Prepare niche genres
songs["niche_genre_text"] = songs["niche_genres"].apply(extract_list)

# Combine artist and genre information
songs["content"] = (
    songs["genre"] + " " +
    songs["niche_genre_text"]
)

print("\nContent features prepared successfully!")

print("\nSample content:")
print(songs[["name", "artist_text", "genre", "content"]].head(10))




# Convert song metadata into numerical vectors
tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(songs["content"])

print("\nTF-IDF conversion successful!")
print("Matrix shape:", tfidf_matrix.shape)
print("Number of songs:", tfidf_matrix.shape[0])
print("Number of features:", tfidf_matrix.shape[1])

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

# Select audio features
audio_features = [
    "danceability",
    "energy",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo"
]

# Normalize audio features
from sklearn.preprocessing import normalize

scaler = StandardScaler()
audio_matrix = scaler.fit_transform(songs[audio_features])

audio_matrix = normalize(audio_matrix)

print("\nAudio features normalized successfully!")
print("Audio matrix shape:", audio_matrix.shape)


from scipy.sparse import hstack, csr_matrix

# Combine text features and audio features
combined_matrix = hstack([
    tfidf_matrix * 0.5,
    csr_matrix(audio_matrix) * 0.5
])
print("\nFeature matrix check:")
print("TF-IDF matrix shape:", tfidf_matrix.shape)
print("Audio matrix shape:", audio_matrix.shape)
print("Combined matrix shape:", combined_matrix.shape)

print("\nCombined feature matrix created successfully!")
print("Combined matrix shape:", combined_matrix.shape)


# Inspect audio features for Believer by Ozzy Osbourne
believer = songs[
    (songs["name"].str.casefold() == "believer") &
    (songs["artist_text"].str.contains(
        "Ozzy Osbourne", case=False, regex=False
    ))
]

print("\nBeliever audio features:")
print(
    believer[
        [
            "name",
            "artist_text",
            "danceability",
            "energy",
            "acousticness",
            "instrumentalness",
            "valence",
            "tempo"
        ]
    ].to_string(index=False)
)




def recommend_songs(song_name, artist_name, number_of_recommendations=5):

    # Find the song using its title and artist
    song_index = songs[
        (songs["name"].str.casefold() == song_name.casefold()) &
        (songs["artist_text"].str.contains(
            artist_name, case=False, regex=False
        ))
    ].index

    if len(song_index) == 0:
        print("Song and artist combination not found.")
        return []

    # Calculate combined similarity
    similarity_scores = cosine_similarity(
        combined_matrix[song_index[0]],
        combined_matrix
    ).flatten()

    # Sort songs by similarity
    similar_indices = similarity_scores.argsort()[::-1]

    recommendations = []
    seen_ids = set()

    for index in similar_indices:

        # Skip the original song
        if index in song_index:
            continue

        song = songs.iloc[index]
        spotify_id = song["id"]

        # Avoid duplicate Spotify IDs
        if spotify_id in seen_ids:
            continue

        seen_ids.add(spotify_id)

        recommendations.append({
            "spotify_id": spotify_id,
            "song": song["name"],
            "artist": song["artist_text"],
            "similarity": round(
                float(similarity_scores[index]), 4
            )
        })

        if len(recommendations) == number_of_recommendations:
            break

    return recommendations


if __name__ == "__main__":

    # Shape of You metadata check
    shape_of_you = songs[
        (songs["name"].str.casefold() == "shape of you") &
        (songs["artist_text"].str.contains(
            "Ed Sheeran", case=False, regex=False
        ))
    ]

    columns_to_display = [
        "name", "artist_text", "genre", "niche_genre_text",
        "danceability", "energy", "acousticness",
        "instrumentalness", "valence", "tempo"
    ]

    print("\nShape of You metadata:")
    print(shape_of_you[columns_to_display].to_string(index=False))

    print("\nNumber of Shape of You entries:", len(shape_of_you))

    print("\nAre audio features identical?")
    print(shape_of_you[audio_features].duplicated().any())

    print("\nSpotify IDs of Shape of You:")
    print(shape_of_you["id"].to_string(index=False))

    # Test recommendations
    test_songs = [
        ("Shape of You", "Ed Sheeran"),
        ("Believer", "Ozzy Osbourne"),
        ("Blinding Lights", "The Weeknd"),
        ("Lose Yourself", "Eminem")
    ]

    for song, artist in test_songs:
        print(f"\nRecommendations for {song} - {artist}:")

        results = recommend_songs(song, artist)

        if results:
            for item in results:
                print(
                    f"{item['song']} - {item['artist']} "
                    f"(Similarity: {item['similarity']})"
                )
        else:
            print("No recommendations found.")

    print("\nGenre distribution:")
    print(songs["genre"].value_counts().head(15))