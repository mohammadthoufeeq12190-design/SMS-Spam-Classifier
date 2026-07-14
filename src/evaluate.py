import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


class ModelEvaluator:

    def __init__(self, dataframe):

        self.df = dataframe

        self.vectorizer = joblib.load("models/tfidf.pkl")

        self.model = joblib.load("models/random_forest.pkl")

    def evaluate(self):

        label_column = self.df.columns[0]
        message_column = self.df.columns[1]

        X = self.df[message_column].astype(str)
        y = self.df[label_column]

        X = self.vectorizer.transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        predictions = self.model.predict(X_test)

        print("=" * 60)
        print("MODEL EVALUATION")
        print("=" * 60)

        print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")

        print("\nClassification Report\n")
        print(classification_report(y_test, predictions))

        cm = confusion_matrix(y_test, predictions)

        os.makedirs("outputs", exist_ok=True)

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=self.model.classes_
        )

        disp.plot()

        plt.title("Confusion Matrix")

        plt.savefig("outputs/confusion_matrix.png")

        plt.show()

        print("\n✅ Confusion Matrix saved inside outputs folder")


if __name__ == "__main__":

    file_path = r"C:\Users\thouf\Downloads\ham_spam.csv"

    try:
        df = pd.read_csv(file_path, encoding="latin-1")
    except UnicodeDecodeError:
        df = pd.read_csv(file_path)

    evaluator = ModelEvaluator(df)

    evaluator.evaluate()