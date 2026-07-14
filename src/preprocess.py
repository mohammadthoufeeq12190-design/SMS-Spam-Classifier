import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources (only needed the first time)
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")


class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def to_lowercase(self, text):
        """Convert text to lowercase"""
        return text.lower()

    def remove_urls(self, text):
        """Remove URLs"""
        return re.sub(r"http\S+|www\S+", "", text)

    def remove_numbers(self, text):
        """Remove numbers"""
        return re.sub(r"\d+", "", text)

    def remove_punctuation(self, text):
        """Remove punctuation"""
        return text.translate(str.maketrans("", "", string.punctuation))

    def remove_extra_spaces(self, text):
        """Remove extra spaces"""
        return re.sub(r"\s+", " ", text).strip()

    def tokenize(self, text):
        """Split text into words"""
        return text.split()

    def remove_stopwords(self, words):
        """Remove common English stopwords"""
        return [word for word in words if word not in self.stop_words]

    def lemmatize_words(self, words):
        """Convert words to root form"""
        return [self.lemmatizer.lemmatize(word) for word in words]

    def clean_text(self, text):
        """
        Complete preprocessing pipeline
        """

        text = self.to_lowercase(text)

        text = self.remove_urls(text)

        text = self.remove_numbers(text)

        text = self.remove_punctuation(text)

        text = self.remove_extra_spaces(text)

        words = self.tokenize(text)

        words = self.remove_stopwords(words)

        words = self.lemmatize_words(words)

        cleaned_text = " ".join(words)

        return cleaned_text


if __name__ == "__main__":

    sample_text = """
    Congratulations!! You have won ₹10,000.
    Click here: https://abc.com to claim your FREE prize.
    """

    processor = TextPreprocessor()

    cleaned = processor.clean_text(sample_text)

    print("=" * 60)
    print("ORIGINAL TEXT")
    print("=" * 60)
    print(sample_text)

    print("\n" + "=" * 60)
    print("CLEANED TEXT")
    print("=" * 60)
    print(cleaned)