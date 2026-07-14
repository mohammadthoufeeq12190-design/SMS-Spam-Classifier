import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


class FeatureEngineering:

    def __init__(self, dataframe):

        self.df = dataframe

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )

    def prepare_data(self):

        # First column = Label
        label_column = self.df.columns[0]

        # Second column = Message
        message_column = self.df.columns[1]

        X = self.df[message_column].astype(str)

        y = self.df[label_column]

        return X, y

    def vectorize(self):

        X, y = self.prepare_data()

        X_vectorized = self.vectorizer.fit_transform(X)

        return X_vectorized, y

    def train_test(self):

        X_vectorized, y = self.vectorize()

        X_train, X_test, y_train, y_test = train_test_split(
            X_vectorized,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        return X_train, X_test, y_train, y_test

    def save_vectorizer(self):

        joblib.dump(self.vectorizer, "models/tfidf.pkl")

        print("✅ TF-IDF Vectorizer Saved")


if __name__ == "__main__":

    file_path = r"C:\Users\thouf\Downloads\ham_spam.csv"

    try:
        df = pd.read_csv(file_path, encoding="latin-1")
    except:
        df = pd.read_csv(file_path)

    feature = FeatureEngineering(df)

    X_train, X_test, y_train, y_test = feature.train_test()

    feature.save_vectorizer()

    print("=" * 60)

    print("Training Shape")

    print(X_train.shape)

    print("=" * 60)

    print("Testing Shape")

    print(X_test.shape)

    print("=" * 60)

    print("Training Labels")

    print(y_train.shape)

    print("=" * 60)

    print("Testing Labels")

    print(y_test.shape)