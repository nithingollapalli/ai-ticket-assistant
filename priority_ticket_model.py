import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report


# Load dataset
df = pd.read_csv("cleaned_tickets.csv")


# Features and target
X = df["Combined_Text"]
y = df["Ticket Priority"]


# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1,2),
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# Train Model
model = LinearSVC()
model.fit(X_train_tfidf, y_train)


# Predictions
predictions = model.predict(X_test_tfidf)


# Evaluation
print(classification_report(y_test, predictions))