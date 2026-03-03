import pandas as pd
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("tmdb_5000_movies.csv")

# Keep required columns
df = df[["budget", "revenue", "runtime", "popularity", "genres"]]

# Remove rows with zero budget or revenue
df = df[(df["budget"] > 0) & (df["revenue"] > 0)]

# Create success column (Hit = 1, Flop = 0)
df["success"] = (df["revenue"] > df["budget"]).astype(int)

# Extract first genre from JSON
def extract_genre(genre_str):
    genres = json.loads(genre_str)
    if len(genres) > 0:
        return genres[0]["name"]
    return "Unknown"

df["genre"] = df["genres"].apply(extract_genre)

# Drop original genres and revenue
df = df.drop(columns=["genres", "revenue"])

# Remove missing values
df = df.dropna()

# Encode genre
le = LabelEncoder()
df["genre"] = le.fit_transform(df["genre"])

# Features & target
X = df.drop("success", axis=1)
y = df["success"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model & encoder
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(le, open("encoder.pkl", "wb"))

print("Model trained and saved successfully!")