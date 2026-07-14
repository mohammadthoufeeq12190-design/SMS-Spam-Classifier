import pandas as pd


class DataLoader:

    def __init__(self, file_path):
        self.file_path = file_path

    def load_dataset(self):
        """
        Load the CSV dataset.
        """
        try:
            # Try UTF-8 first
            df = pd.read_csv(self.file_path, encoding="utf-8")
            print("✅ Dataset loaded successfully!")
            return df

        except UnicodeDecodeError:
            # If UTF-8 fails, try Latin-1
            df = pd.read_csv(self.file_path, encoding="latin-1")
            print("✅ Dataset loaded successfully using latin-1 encoding!")
            return df

        except FileNotFoundError:
            print("❌ File not found!")
            return None

        except Exception as e:
            print(f"❌ Error: {e}")
            return None


if __name__ == "__main__":

    file_path = r"C:\Users\thouf\Downloads\ham_spam.csv"

    loader = DataLoader(file_path)

    dataset = loader.load_dataset()

    if dataset is not None:
        print("\nFirst 5 Rows:")
        print(dataset.head())

        print("\nShape:")
        print(dataset.shape)

        print("\nColumns:")
        print(dataset.columns)

        print("\nMissing Values:")
        print(dataset.isnull().sum())