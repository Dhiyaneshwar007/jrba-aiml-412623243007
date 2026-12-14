# AI-assisted (ChatGPT); checked by me.

import sys
import re

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]
# AI-assisted (ChatGPT); checked by me.
def clean_text(text):
    text = text.lower()

    text = re.sub(r"[^a-z0-9 ]", " ", text)

    text = re.sub(r" +", " ", text)

    return text.strip()
# AI-assisted (ChatGPT); checked by me.
def build_text_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=clean_text,
                ngram_range=(1, 2)
            )
        ),
        (
            "nb",
            MultinomialNB(alpha=0.1)
        )
    ])
# AI-assisted (ChatGPT); checked by me.
def train_and_evaluate(df):

    X = df["text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.25,
            stratify=y,
            random_state=42
        )
    )

    model = build_text_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),

        "macro_f1": round(
            f1_score(
                y_test,
                predictions,
                average="macro"
            ), 3
        )
    }

    return model, metrics, X_test, y_test
# AI-assisted (ChatGPT); verification pending.
def top_words(model, category, n=5):

    vectorizer = model.named_steps["tfidf"]

    classifier = model.named_steps["nb"]

    words = vectorizer.get_feature_names_out()

    class_index = list(
        classifier.classes_
    ).index(category)

    log_probabilities = (
        classifier.feature_log_prob_[class_index]
    )

    ranked = sorted(
        zip(words, log_probabilities),
        key=lambda item: (-item[1], item[0])
    )

    return [
        str(word)
        for word, score in ranked[:n]
    ]
# AI-assisted (ChatGPT); verification pending.
def predict_ticket(
    model,
    text,
    min_confidence=0.5
):

    probabilities = model.predict_proba(
        [text]
    )[0]

    best_index = int(
        probabilities.argmax()
    )

    probability = float(
        probabilities[best_index]
    )

    category = str(
        model.named_steps["nb"]
        .classes_[best_index]
    )

    if probability < min_confidence:
        category = "needs_human"

    return category, round(probability, 2)
# AI-assisted (ChatGPT); verification pending.
def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    if not argv or not " ".join(argv).strip():
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )

        return 1

    text = " ".join(argv)

    df = pd.read_csv("data/tickets.csv")

    model = build_text_model()

    model.fit(
        df["text"],
        df["category"]
    )

    category, probability = predict_ticket(
        model,
        text
    )

    if category == "needs_human":

        print(
            f"{category} ({probability:.2f})"
            " - send to a support agent"
        )

    else:

        print(
            f"{category} ({probability:.2f})"
        )

    return 0
if __name__ == "__main__":
    sys.exit(main())