import joblib

# Load saved model and vectorizer
vectorizer = joblib.load("models/tfidf.pkl")
model = joblib.load("models/random_forest.pkl")

print("=" * 60)
print("SMS SPAM CLASSIFIER")
print("=" * 60)

while True:

    message = input("\nEnter SMS Message (or type 'exit' to quit): ")

    if message.lower() == "exit":
        print("Goodbye!")
        break

    message_vector = vectorizer.transform([message])

    prediction = model.predict(message_vector)[0]

    print("\nPrediction:", prediction.upper())