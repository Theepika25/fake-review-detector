from flask import Flask, render_template, request
import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load data
data = pd.read_csv("reviews.csv")

# Preprocess
def clean_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return " ".join(words)

data['cleaned'] = data['review_text'].apply(clean_text)

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['cleaned'])
y = data['label']

model = LogisticRegression()
model.fit(X, y)

# Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    review = request.form['review']
    review_clean = clean_text(review)
    review_vec = vectorizer.transform([review_clean])

    prediction = model.predict(review_vec)[0]
    prob = model.predict_proba(review_vec)[0]

    if prediction == 1:
        result = "REAL Review"
    else:
        result = "FAKE Review"

    confidence = round(max(prob), 2)

    return render_template('index.html', prediction=result, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)