import pandas as pd
import matplotlib.pyplot as plt


class EDA:

    def __init__(self, dataframe):
        self.df = dataframe

    def basic_info(self):
        print("=" * 60)
        print("FIRST 5 ROWS")
        print("=" * 60)
        print(self.df.head())

        print("\n" + "=" * 60)
        print("LAST 5 ROWS")
        print("=" * 60)
        print(self.df.tail())

        print("\n" + "=" * 60)
        print("DATASET SHAPE")
        print("=" * 60)
        print(self.df.shape)

        print("\n" + "=" * 60)
        print("COLUMN NAMES")
        print("=" * 60)
        print(self.df.columns.tolist())

        print("\n" + "=" * 60)
        print("DATA TYPES")
        print("=" * 60)
        print(self.df.dtypes)

        print("\n" + "=" * 60)
        print("MISSING VALUES")
        print("=" * 60)
        print(self.df.isnull().sum())

    def class_distribution(self):

        label_column = self.df.columns[0]

        counts = self.df[label_column].value_counts()

        print("\nClass Distribution")
        print(counts)

        plt.figure(figsize=(6,4))
        counts.plot(kind="bar")

        plt.title("Spam vs Ham Messages")
        plt.xlabel("Class")
        plt.ylabel("Count")

        plt.tight_layout()

        plt.show()

    def message_length(self):

        message_column = self.df.columns[1]

        self.df["Message_Length"] = self.df[message_column].astype(str).apply(len)

        print("\nMessage Length Statistics")
        print(self.df["Message_Length"].describe())

        plt.figure(figsize=(8,5))

        plt.hist(self.df["Message_Length"], bins=30)

        plt.title("Message Length Distribution")

        plt.xlabel("Characters")

        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.show()


if __name__ == "__main__":

    file_path = r"C:\Users\thouf\Downloads\ham_spam.csv"

    try:
        df = pd.read_csv(file_path, encoding="latin-1")
    except:
        df = pd.read_csv(file_path)

    analysis = EDA(df)

    analysis.basic_info()

    analysis.class_distribution()

    analysis.message_length()