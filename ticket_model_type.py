import pandas as pd
import numpy as np
import matplotlib as mpl
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

df = pd.read_csv("/Users/nithingollapalli/Downloads/customer_support_tickets.csv")
df["Combined_Text"] = (
    df["Ticket Subject"].astype(str) + " " +  # I am creating a function combined text and then putting ticket subjectt and ticket descripotion in it while making the type string and doing + + so that we can add space in between the output#
    df["Product Purchased"].astype(str) + " " +
    df["Ticket Channel"].astype(str)
)
print(df["Combined_Text"].head(30))

df.to_csv("cleaned_tickets.csv", index=False) # we are exporting as a new file saving it, so that we dont mess with the original, and also removing a first tab like the index tab because we dont need it #

x = df["Combined_Text"]
y = df["Ticket Type"]

#below we write the test split model because we already have the combined text which combines ticket description and the product now we gotta use combined text and ticket type to train models#
# below we train where we do a testing and training split where 0.2 is 80% training and 20% testing, and ramdom_state 42 is just to have randomness for shuffling data before splitting it#
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1,2),
    max_features=30000,
)

x_train_tfidf = vectorizer.fit_transform(x_train)  # learns all the test data fit.transform and transforms it into numerical to test it #
x_test_tfidf = vectorizer.transform(x_test) # we dont do fit_transform again because it already learnt now we test so just do transform #
model = LinearSVC()
model.fit(x_train_tfidf, y_train)
predictions = model.predict(x_test_tfidf) # makes predictions
print(classification_report(y_test, predictions)) # now we compare actual answers y test to the predictions
#With this, we have a general accuracy of 19%, Have used linear SVC instead of logistic regression and still has not shown improvements so going to move on to RAG
