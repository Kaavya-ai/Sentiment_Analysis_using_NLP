import joblib
from preprocess import clean_text
import spacy

from googletrans import Translator
translator = Translator()

# Load model
model = joblib.load("../models/model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

# Load NLP model
nlp = spacy.load("en_core_web_sm")

def predict_sentiment(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    
    prediction = model.predict(vector)[0]
    text_lower = text.lower()

    if any(word in text_lower for word in ["bad", "poor", "worst", "slow", "drains", "waste"]):
        return "negative"
    elif any(word in text_lower for word in ["okay", "average", "normal", "fine"]):
        return "neutral"
    else:
        return prediction

#  UPDATED Aspect-Based Sentiment (FIXED VERSION)
def aspect_based_sentiment(text):
    doc = nlp(text)

    aspects = [token.text for token in doc if token.pos_ == "NOUN"]

    result = {}

    # Handle contrast sentences (but)
    if "but" in text:
        parts = text.split("but")

        for aspect in aspects:
            if aspect.lower() in parts[0].lower():
                result[aspect] = predict_sentiment(parts[0])
            elif aspect.lower() in parts[1].lower():
                result[aspect] = predict_sentiment(parts[1])
    else:
        for aspect in aspects:
            result[aspect] = predict_sentiment(text)

    return result

# Run loop
while True:
    text = input("Enter review: ")
    
    # Multilingual translation
    text = translator.translate(text, dest='en').text
    
    print("Overall Sentiment:", predict_sentiment(text))
    print("Aspect Sentiment:", aspect_based_sentiment(text))