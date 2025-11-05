# ============================================================
# N-GRAM MODELS (Unigram, Bigram, Trigram) using NLTK
# ============================================================
# 🧩 INSTALL THESE COMMANDS FIRST (Run in CMD or Terminal):
# ------------------------------------------------------------
# pip install nltk
# ============================================================

from nltk.util import ngrams

# unigram model
n = 1
sentence = 'India is a vast and diverse country in South Asia, known for its rich cultural heritage, ancient history, and vibrant traditions. It is the world’s largest democracy and home to over 1.4 billion people, with hundreds of languages spoken across its many regions. India is famous for landmarks like the Taj Mahal, its colorful festivals, spiritual teachings like yoga, and a cuisine full of spices and flavors. From the snow-capped Himalayas in the north to the tropical beaches in the south, India’s geography is as varied as its culture. Today, it is also a rapidly growing economy with a strong presence in technology, science, and space exploration.'

unigrams = ngrams(sentence.split(), n)
print(f"\n***********   UNIGRAM    ************************")
for item in unigrams:
    print(item)

# bigram model
n = 2
unigrams = ngrams(sentence.split(), n)
print(f"\n***********   BIGRAM    ************************")
for item in unigrams:
    print(item)

# trigram model
n = 3
unigrams = ngrams(sentence.split(), n)
print(f"\n***********   TRIGRAM    ************************")
for item in unigrams:
    print(item)
