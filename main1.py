import pandas as pd

# Load dataset
data = pd.read_csv("reviews.csv")

# Show first few rows
print("Dataset Preview:")
print(data.head())

# Check columns
print("\nColumns in dataset:")
print(data.columns)

# Count labels
print("\nLabel Count:")
print(data['label'].value_counts())
import nltk
import string
from nltk.corpus import stopwords

nltk.download('stopwords')

# Text cleaning function
def clean_text(text):
    text = text.lower()  # lowercase
    text = "".join([char for char in text if char not in string.punctuation])  # remove punctuation
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]  # remove stopwords
    return " ".join(words)

# Apply cleaning
data['cleaned'] = data['review_text'].apply(clean_text)

print("\nCleaned Data Preview:")
print(data[['review_text', 'cleaned']].head())
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Features and labels
X = data['cleaned']
y = data['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Convert text to numbers
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Predict
y_pred = model.predict(X_test_vec)

# Accuracy
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
while True:
    review = input("\nEnter a review (or type 'exit' to stop): ")

    if review.lower() == 'exit':
        break

    # Clean the input
    review_clean = clean_text(review)

    # Convert to vector
    review_vec = vectorizer.transform([review_clean])

    # Predict
    prediction = model.predict(review_vec)[0]
    probability = model.predict_proba(review_vec)[0]

    if prediction == 1:
        print("✅ This is a REAL review")
    else:
        print("❌ This is a FAKE review")

    print("Confidence:", round(max(probability), 2))
