from content_based import (
    recommend_songs as get_content_recommendations,
    songs,
    combined_matrix
)

from recommend import get_collaborative_recommendations

from sklearn.metrics.pairwise import cosine_similarity

import pandas as pd
import numpy as np
# Load matched Spotify and Last.fm songs
matched_songs = pd.read_csv("datasets/matched_songs.csv")

print("Matched songs dataset loaded successfully!")
print("Total matched songs:", len(matched_songs))

# Prepare song matching columns
matched_songs["song_key"] = (
    matched_songs["spotify_name"].str.casefold().str.strip()
)

matched_songs["artist_key"] = (
    matched_songs["spotify_artist"].str.casefold().str.strip()
)

print("\nMatching columns prepared successfully!")

print(
    matched_songs[
        ["spotify_id", "spotify_name", "spotify_artist"]
    ].head()
)

def get_matched_content_recommendations(
    song_name,
    artist_name,
    number_of_recommendations=10
):
    # Find the selected song in the Spotify dataset
    selected_song = songs[
        (songs["name"].str.casefold() == song_name.casefold()) &
        (songs["artist_text"].str.contains(
            artist_name, case=False, regex=False
        ))
    ]

    if selected_song.empty:
        return {}

    selected_index = selected_song.index[0]

    # Find the matched Spotify songs in the original dataset
    matched_ids = matched_songs["spotify_id"].tolist()

    matched_rows = songs[songs["id"].isin(matched_ids)]

    matched_indices = matched_rows.index

    # Calculate similarity with matched songs
    similarity_scores = cosine_similarity(
        combined_matrix[selected_index],
        combined_matrix[matched_indices]
    ).flatten()

    recommendations = {}

    for position, matched_index in enumerate(matched_indices):

        if matched_index == selected_index:
            continue

        spotify_id = songs.loc[matched_index, "id"]

        recommendations[spotify_id] = float(
            similarity_scores[position]
        )

    return dict(
        sorted(
            recommendations.items(),
            key=lambda item: item[1],
            reverse=True
        )[:number_of_recommendations]
    )
def find_matched_song(song_name, artist_name):

    matched = matched_songs[
        (matched_songs["song_key"] == song_name.casefold().strip()) &
        (matched_songs["artist_key"] == artist_name.casefold().strip())
    ]

    if matched.empty:
        print("Song not found in the matched dataset.")
        return None

    return matched.iloc[0]


def hybrid_recommendations(song_name, artist_name, number_of_recommendations=5):

    # Find the input song in the matched dataset
    matched_song = find_matched_song(song_name, artist_name)

    if matched_song is None:
        return []

    spotify_song = matched_song["spotify_name"]
    spotify_artist = matched_song["spotify_artist"]

    # Get content-based recommendations from matched songs
    content_scores = get_matched_content_recommendations(
        spotify_song,
        spotify_artist,
        number_of_recommendations=10
    )

    # Get collaborative recommendations
    collaborative_recs = get_collaborative_recommendations(
        f"{song_name} - {artist_name}",
        number_of_recommendations=10
    )

    # Store collaborative recommendation scores
    collaborative_scores = {}

    for song in collaborative_recs:
        matched = matched_songs[
            (matched_songs["song_key"] ==
             song["song"].rsplit(" - ", 1)[0].casefold().strip()) &
            (matched_songs["artist_key"] ==
             song["song"].rsplit(" - ", 1)[1].casefold().strip())
        ]

        if not matched.empty:
            spotify_id = matched.iloc[0]["spotify_id"]
            collaborative_scores[spotify_id] = song["similarity"] / 100

    # Check recommendations common to both models
    common_songs = set(content_scores) & set(collaborative_scores)

    print("\nRecommendations found by both models:",
          len(common_songs))

    # Check overlap with matched dataset
    matched_ids = set(matched_songs["spotify_id"])
    content_matched_ids = set(content_scores) & matched_ids

    print("\nContent recommendations:", len(content_scores))
    print("Content recommendations found in matched dataset:",
          len(content_matched_ids))
    print("Collaborative recommendations:", len(collaborative_scores))

    # Combine both recommendation scores
    all_song_ids = set(content_scores) | set(collaborative_scores)

    hybrid_results = []

    for spotify_id in all_song_ids:

        content_score = content_scores.get(spotify_id, 0)
        collaborative_score = collaborative_scores.get(spotify_id, 0)

        available_scores = []

        if spotify_id in content_scores:
            available_scores.append(content_score)

        if spotify_id in collaborative_scores:
            available_scores.append(collaborative_score)

        hybrid_score = sum(available_scores) / len(available_scores)

        song_info = matched_songs[
            matched_songs["spotify_id"] == spotify_id
        ]

        if not song_info.empty:
            song_info = song_info.iloc[0]

            hybrid_results.append({
                "song": song_info["spotify_name"],
                "artist": song_info["spotify_artist"],
                "content_score": round(content_score, 4),
                "collaborative_score": round(collaborative_score, 4),
                "hybrid_score": round(hybrid_score, 4)
            })

    hybrid_results.sort(
        key=lambda x: x["hybrid_score"],
        reverse=True
    )

    return hybrid_results[:number_of_recommendations]


    # Test song matching
result = find_matched_song("You", "Bad Religion")

if result is not None:
    print("\nMatched song found:")
    print("Spotify ID:", result["spotify_id"])
    print("Song:", result["spotify_name"])
    print("Artist:", result["spotify_artist"])

# Test hybrid recommendation system
print("\nHYBRID MUSIC RECOMMENDATIONS")

recommendations = hybrid_recommendations(
    "You",
    "Bad Religion",
    number_of_recommendations=5
)

for i, song in enumerate(recommendations, start=1):
    print(f"\n{i}. {song['song']} - {song['artist']}")
    print("Content score:", song["content_score"])
    print("Collaborative score:", song["collaborative_score"])
    print("Hybrid score:", song["hybrid_score"])