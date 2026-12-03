# Intelligent Music Recommendation System

## Overview

The Intelligent Music Recommendation System is a Python-based project that recommends songs using content-based filtering, collaborative filtering, and hybrid recommendation techniques.

It combines Spotify song metadata and audio features with Last.fm listening records to identify similar songs and generate ranked recommendations.

## Features

- **Content-Based Filtering:** Recommends songs based on genre, niche genres, and audio features.
- **Collaborative Filtering:** Uses user listening patterns and item-based K-Nearest Neighbors (KNN) to identify songs with similar listening behaviour.
- **Hybrid Recommendation:** Combines content-based and collaborative recommendation scores to generate ranked song suggestions.
- **TF-IDF Vectorization:** Converts genre-related text into numerical features.
- **Cosine Similarity:** Measures similarity between songs based on their feature representations.
- **Audio Feature Processing:** Uses danceability, energy, acousticness, instrumentalness, valence, and tempo.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- TF-IDF Vectorization
- K-Nearest Neighbors (KNN)
- Cosine Similarity

## Recommendation Techniques

### 1. Content-Based Filtering

This approach recommends songs based on similarities in their metadata and audio characteristics.

- Processes genre and niche genre information using TF-IDF vectorization.
- Scales numerical audio features.
- Combines text and audio features.
- Uses cosine similarity to identify similar songs.

### 2. Collaborative Filtering

This approach uses user listening history to identify songs with similar listening patterns.

- Creates a user-song interaction matrix.
- Converts the interaction data into a sparse matrix.
- Applies item-based KNN with cosine distance.
- Generates recommendations based on listening-pattern similarity.

### 3. Hybrid Recommendation

The hybrid approach combines the results from content-based and collaborative filtering.

- Matches songs between the Spotify and Last.fm datasets using song titles and artist names.
- Retrieves content-based and collaborative recommendations.
- Combines the available recommendation scores.
- Ranks the resulting songs using their hybrid scores.

## Dataset Information

This project uses two datasets:

**1. Spotify Song Metadata**

Contains song information, genres, and audio features such as:
- Danceability
- Energy
- Acousticness
- Instrumentalness
- Valence
- Tempo

Dataset: *550K Spotify Songs: Audio, Lyrics & Genres* (Kaggle).

**2. Last.fm Listening Data**

Contains user listening records used for collaborative filtering.

The datasets are matched using song titles and artist names to create a smaller dataset for hybrid recommendations.

**Note:** Dataset files are not included in this repository. Obtain them from their respective original sources and place them in the required folders. Follow the applicable dataset licenses and attribution requirements.

## Project Structure

```text
Intelligent-Music-Recommendation-System/
│
├── datasets/
│   ├── listening_data.csv
│   ├── matched_songs.csv
│   └── spotify_metadata/
│       ├── songs.csv
│       └── artists.csv
│
├── recommend.py
├── content_based.py
├── hybrid.py
├── match_datasets.py
├── inspect_spotify.py
├── inspect_matched.py
├── check_data.py
│
├── README.md
└── requirements.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Aiswarya-Lisy/Intelligent-Music-Recommendation-System.git
```

### 2. Navigate to the project directory

```bash
cd Intelligent-Music-Recommendation-System
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the datasets

Place the required dataset files in the `datasets` folder, following the project structure above.

### 6. Run the recommendation scripts

Collaborative filtering:

```bash
python recommend.py
```

Content-based filtering:

```bash
python content_based.py
```

Hybrid recommendation:

```bash
python hybrid.py
```

## Limitations

- Hybrid recommendations depend on songs successfully matched between the two datasets.
- The available listening history is limited, which can affect collaborative recommendation quality.
- Some songs may not be found because of differences in song titles or artist names between datasets.
- Similarity scores represent similarity between songs or listening patterns; they are not recommendation accuracy percentages.
- The current implementation does not perform automatic mood detection or mood classification.

## Future Improvements

- Incorporate mood classification into the recommendation process.
- Explore additional audio and contextual features.
- Expand the listening-history dataset.
- Improve song matching across datasets.
- Develop a user-friendly interface for song recommendations.

## Dataset Attribution

The Spotify dataset used in this project is *550K Spotify Songs: Audio, Lyrics & Genres*, obtained from Kaggle. It is distributed under the **CC BY-NC-SA 4.0** license. Please retain appropriate attribution and follow its non-commercial and share-alike conditions.

Add the original Last.fm dataset name, source URL, and license here before publishing the repository.

---

**Project:** Intelligent Music Recommendation System  
**Language:** Python