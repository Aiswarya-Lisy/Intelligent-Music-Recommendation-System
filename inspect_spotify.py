import pandas as pd
import json
import re
import unicodedata

songs_path = "datasets/spotify_metadata/songs.csv"
artists_path = "datasets/spotify_metadata/artists.csv"

songs = pd.read_csv(songs_path, nrows=5)
artists = pd.read_csv(artists_path, nrows=5)

print("\n--- SONGS DATASET ---")
print("Columns:", songs.columns.tolist())
print(songs.head())

print("\n--- ARTISTS DATASET ---")
print("Columns:", artists.columns.tolist())
print(artists.head())

# Inspect existing Last.fm dataset
lastfm = pd.read_csv("datasets/listening_data.csv", nrows=5)

print("\n--- LAST.FM DATASET ---")
print("Columns:", lastfm.columns.tolist())
print(lastfm.head())

print("\n--- SPOTIFY SONG AND ARTIST EXAMPLES ---")

for index, row in songs.iterrows():
    print("Song:", row["name"])
    print("Artist:", row["artists"])
    print()

print("--- LAST.FM EXAMPLES ---")

for index, row in lastfm.head(5).iterrows():
    print("Song:", row["track_name"])
    print("Artist:", row["artist_name"])
    print()

    

# Normalize song and artist names
def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", text).strip().casefold()


# Load only the required Spotify columns
spotify = pd.read_csv(
    "datasets/spotify_metadata/songs.csv",
    usecols=["name", "artists"],
    dtype=str
)

# Load Last.fm data
lastfm_full = pd.read_csv("datasets/listening_data.csv")

# Extract Spotify song-artist combinations
spotify_pairs = set()

for _, row in spotify.iterrows():
    try:
        artist_list = json.loads(row["artists"])
    except (ValueError, TypeError):
        artist_list = []

    if isinstance(artist_list, str):
        artist_list = [artist_list]

    for artist in artist_list:
        pair = (
            normalize(row["name"]),
            normalize(artist)
        )
        spotify_pairs.add(pair)


# Extract Last.fm song-artist combinations
lastfm_pairs = set()

for _, row in lastfm_full.iterrows():
    pair = (
        normalize(row["track_name"]),
        normalize(row["artist_name"])
    )
    lastfm_pairs.add(pair)


# Find matching combinations
matched_pairs = spotify_pairs.intersection(lastfm_pairs)

print("\n--- DATASET OVERLAP RESULTS ---")
print("Unique Spotify song-artist combinations:", len(spotify_pairs))
print("Unique Last.fm song-artist combinations:", len(lastfm_pairs))
print("Matching combinations:", len(matched_pairs))
print("Spotify coverage of Last.fm:", round(
    len(matched_pairs) / len(lastfm_pairs) * 100, 2
), "%")