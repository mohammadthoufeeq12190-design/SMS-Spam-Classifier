import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


class SpamClassifier:

    def __init__(self, dataframe):

        self.df = dataframe

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )

        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

    def prepare_data(self):

        label_column = self.df.columns[0]
        message_column = self.df.columns[1]

        X = self.df[message_column].astype(str)
        y = self.df[label_column]

        return X, y

    def train(self):

        X, y = self.prepare_data()

        X = self.vectorizer.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        self.model.fit(X_train, y_train)

        predictions = self.model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        print("=" * 60)
        print(f"Model Accuracy : {accuracy:.4f}")
        print("=" * 60)

        joblib.dump(self.vectorizer, "models/tfidf.pkl")
        joblib.dump(self.model, "models/random_forest.pkl")

        print("✅ TF-IDF Saved")
        print("✅ Random Forest Model Saved")


if __name__ == "__main__":

    file_path = r"C:\Users\thouf\Downloads\ham_spam.csv"

    try:
        df = pd.read_csv(file_path, encoding="latin-1")
    except:
        df = pd.read_csv(file_path)

    classifier = SpamClassifier(df)

    classifier.train()