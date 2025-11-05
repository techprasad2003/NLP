# ==========================
# Text Representation: BoW, TF-IDF, Word2Vec
# ==========================
# python -m pip install --upgrade pip setuptools wheel
# pip uninstall -y numpy gensim
# pip cache purge           # optional but helps ensure clean reinstall
# pip install --no-cache-dir numpy==1.24.3
# pip install --no-cache-dir gensim==4.3.1

# 1. Install libraries (only needed once)
# pip install pandas scikit-learn gensim nltk



# ============================================================
# TEXT REPRESENTATION: Bag of Words (BoW), TF-IDF, Word2Vec
# ============================================================
# 🧩 INSTALL THESE COMMANDS FIRST (Run in CMD or Terminal):
# ------------------------------------------------------------
# python -m pip install --upgrade pip setuptools wheel
# pip uninstall -y numpy gensim
# pip cache purge          # optional, cleans old cache
# pip install --no-cache-dir numpy==1.24.3
# pip install --no-cache-dir gensim==4.3.1
#
# ✅ Required Libraries (run once):
# pip install pandas scikit-learn gensim nltk
# ============================================================
 

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from gensim.models import Word2Vec
import numpy as np

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

# --------------------------
# Step 1: Sample dataset
# --------------------------
data = {
    'text': [
        "Machine learning is amazing",
        "Natural language processing is a branch of AI",
        "Deep learning drives modern AI",
        "AI will shape the future of technology"
    ]
}
df = pd.DataFrame(data)

# --------------------------
# Step 2: Preprocessing
# --------------------------
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()  # Lowercase
    text = re.sub(r'[^a-z\s]', '', text)  # Remove special chars/numbers
    words = word_tokenize(text)  # Tokenize
    words = [w for w in words if w not in stop_words]  # Remove stopwords
    return " ".join(words)

df['clean_text'] = df['text'].apply(preprocess)

print("\n=== Cleaned Text ===")
print(df[['text', 'clean_text']])

# --------------------------
# Step 3: Bag-of-Words
# --------------------------
vectorizer = CountVectorizer()
bow_matrix = vectorizer.fit_transform(df['clean_text'])

print("\n=== Bag-of-Words Vocabulary ===")
print(vectorizer.get_feature_names_out())
print("\n=== BoW Matrix ===")
print(bow_matrix.toarray())

# --------------------------
# Step 4: TF-IDF
# --------------------------
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df['clean_text'])

print("\n=== TF-IDF Vocabulary ===")
print(tfidf.get_feature_names_out())
print("\n=== TF-IDF Matrix ===")
print(tfidf_matrix.toarray())

# --------------------------
# Step 5: Word2Vec
# --------------------------
# Tokenize into list of words for each doc
tokenized_data = [text.split() for text in df['clean_text']]

# Train Word2Vec model
w2v_model = Word2Vec(sentences=tokenized_data, vector_size=50, window=3, min_count=1, workers=4)

print("\n=== Word2Vec Vector for 'ai' ===")
print(w2v_model.wv['ai'])

print("\n=== Words most similar to 'ai' ===")
print(w2v_model.wv.most_similar('ai'))

# --------------------------
# Step 6: Document Embeddings (average of word vectors)
# --------------------------
def document_vector(doc):
    words = doc.split()
    words = [word for word in words if word in w2v_model.wv]
    if len(words) >= 1:
        return np.mean(w2v_model.wv[words], axis=0)
    else:
        return np.zeros(w2v_model.vector_size)

df['embedding'] = df['clean_text'].apply(document_vector)

print("\n=== Document Embeddings ===")
print(df['embedding'])
