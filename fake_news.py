import pandas as pd

# Load the datasets
fake_df = pd.read_csv('Fake.csv')
real_df = pd.read_csv('True.csv')

# Check files loaded correctly
print("Fake shape:", fake_df.shape)
print("Real shape:", real_df.shape)

# Add labels
fake_df['label'] = 0
real_df['label'] = 1

# Combine
df = pd.concat([fake_df, real_df], ignore_index=True)

# Explore
print("\nCombined Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:", df.columns.tolist())
print("\nLabel Counts:")
print(df['label'].value_counts())

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords
nltk.download('stopwords')

# Initialize stemmer
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    # Convert to lowercase
    text = text.lower()
    # Split into words
    words = text.split()
    # Remove stopwords and apply stemming
    words = [ps.stem(w) for w in words if w not in stop_words]
    # Join back
    return ' '.join(words)

# Apply cleaning to text column
df['text'] = df['text'].apply(clean_text)

print("✅ Text Cleaning Done!")
print("\nCleaned sample:")
print(df['text'][0])
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Separate features and label
X = df['text']
y = df['label']

# Split data - 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert text to numbers using TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("✅ TF-IDF Done!")
print("Training size:", X_train_tfidf.shape)
print("Testing size:", X_test_tfidf.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Train the model
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

print("✅ Model Training Done!")

# Test the model
y_pred = model.predict(X_test_tfidf)

# Evaluate
print("\n📊 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))
print("\n🔢 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Function to predict new news
def predict_news(news):
    cleaned = clean_text(news)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)
    if prediction[0] == 0:
        return "🔴 FAKE NEWS"
    else:
        return "🟢 REAL NEWS"

# Test with sample news
news1 = """Trump says he will ban all imports from China 
           starting next week without any congressional approval"""

news2 = """The Federal Reserve raised interest rates by 
           0.25% in its latest meeting to combat inflation"""

print("\n--- Testing Our Model ---")
print("\nNews 1:", predict_news(news1))
print("\nNews 2:", predict_news(news2))