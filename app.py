import streamlit as st
import joblib

# Load model and vectorizer
vectorizer = joblib.load("models/tfidf.pkl")
model = joblib.load("models/random_forest.pkl")

st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📩",
    layout="centered"
)

st.title("📩 SMS Spam Classifier")

st.write("Enter an SMS message below and click Predict.")

message = st.text_area("Enter SMS Message")

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:

        vector = vectorizer.transform([message])

        prediction = model.predict(vector)[0]

        if prediction.lower() == "spam":
            st.error("🚨 SPAM MESSAGE")

        else:
            st.success("✅ HAM (Normal Message)")