import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("🚀 Loading dataset...")

# Load dataset
df = pd.read_csv("gender_bias.csv")

print("Columns:", df.columns.tolist())

# ✅ Remove rows where text is missing
df = df.dropna(subset=["it_50_delete_info"])

# ✅ Create bias score
df["bias_score"] = df["male_bias_it50"] - df["female_bias_it50"]

# ✅ 🔥 Median-based labeling (GUARANTEED 2 CLASSES)
threshold = df["bias_score"].median()
df["label"] = (df["bias_score"] > threshold).astype(int)

print("\n📊 Label distribution:")
print(df["label"].value_counts())

# ❗ Safety check
if df["label"].nunique() < 2:
    raise ValueError("❌ Still only one class in label. Need both classes.")

# Features and target
X = df["it_50_delete_info"]
y = df["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n🔤 Vectorizing text...")

# TF-IDF vectorization
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("🤖 Training model...")

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)

print(f"\n✅ Accuracy: {acc:.4f}")

# Save model and vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("💾 Model and vectorizer saved successfully!")
print("🎉 TRAINING COMPLETE")