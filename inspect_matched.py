import pandas as pd

matched = pd.read_csv("datasets/matched_songs.csv")

print("Dataset shape:")
print(matched.shape)

print("\nColumn names:")
print(matched.columns.tolist())

print("\nFirst 5 rows:")
print(matched.head().to_string(index=False))

print("\nUnique users:")
print(matched["user_id"].nunique())

print("\nUnique songs:")
print(matched["spotify_id"].nunique())

print("\nInteractions per user:")
print(matched.groupby("user_id").size().describe())

print("\nMost active users:")
print(
    matched.groupby("user_id")["listen_count"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)