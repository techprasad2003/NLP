## pip install nltk
## pip install spacy


from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import nltk

nltk.download('punkt_tab')

string_for_stemming = """My name is Shivam Rameshwar Gadhe. I am from Rahuri.
I am pursuing my B.Tech in Information Technology, SCOE, Kopargaon.
I have been a strong student in academics and also actively participated in extracurricular activities.
Along with my academic progress, I have been involved in various personality development programs and sports.
"""

words = word_tokenize(string_for_stemming)
stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(word) for word in words]

print("\nStemmed Words:\n", stemmed_words)


import spacy
nlp = spacy.load("en_core_web_sm")

about_text = ("My name is Shivam Rameshwar Gadhe. I am from Rahuri. "
              "I am pursuing my B.Tech in Information Technology, SCOE, Kopargaon. "
              "I have been a strong student in academics and also actively participated in extracurricular activities. "
              "Along with my academic progress, I have been involved in various personality development programs and sports.")

about_doc = nlp(about_text)


for token in about_doc:
    print(token.text, token.idx)