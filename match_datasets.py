
import pandas as pd
import json
import re
import unicodedata

# 1. Load datasets
spotify = pd.read_csv(
    "datasets/spotify_metadata/songs.csv",
    usecols=["id", "name", "artists", "genre", "niche_genres",
             "danceability", "energy", "tempo", "valence",
             "acousticness", "instrumentalness", "popularity"],
    dtype=str
)

lastfm = pd.read_csv("datasets/listening_data.csv")


# 2. Normalize text
def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", text).strip().casefold()


# 3. Prepare Spotify song-artist combinations
spotify_records = []

for _, row in spotify.iterrows():

    try:
        artist_list = json.loads(row["artists"])
    except (ValueError, TypeError):
        artist_list = []

    if isinstance(artist_list, str):
        artist_list = [artist_list]

    for artist in artist_list:
        spotify_records.append({
            "song_key": normalize(row["name"]),
            "artist_key": normalize(artist),
            "spotify_id": row["id"],
            "spotify_name": row["name"],
            "spotify_artist": artist,
            "genre": row["genre"],
            "niche_genres": row["niche_genres"],
            "danceability": row["danceability"],
            "energy": row["energy"],
            "tempo": row["tempo"],
            "valence": row["valence"],
            "acousticness": row["acousticness"],
            "instrumentalness": row["instrumentalness"],
            "popularity": row["popularity"]
        })

spotify_data = pd.DataFrame(spotify_records)


# 4. Prepare Last.fm data
lastfm["song_key"] = lastfm["track_name"].apply(normalize)
lastfm["artist_key"] = lastfm["artist_name"].apply(normalize)


# 5. Match both datasets
matched = pd.merge(
    lastfm,
    spotify_data,
    on=["song_key", "artist_key"],
    how="inner"
)


# 6. Remove duplicate song-artist matches
matched = matched.drop_duplicates(
    subset=["song_key", "artist_key"]
)


# 7. Save matching dataset
matched.to_csv(
    "datasets/matched_songs.csv",
    index=False
)


# 8. Display results
print("\n--- MATCHING RESULTS ---")
print("Matched songs:", len(matched))
print("Saved to: datasets/matched_songs.csv")

print("\nSample matched songs:")
print(
    matched[
        ["track_name", "artist_name", "genre", "spotify_id"]
    ].head(10)
)
