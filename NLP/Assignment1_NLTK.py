
## pip install nltk
## pip install spacy


from nltk.tokenize import sent_tokenize, word_tokenize
import nltk
nltk.download('punkt_tab')

example_string = """ My name is Shivam Rameshwar Gadhe. I am from Rahuri.
I am pursuing my BTech in Information Technology, SCOE, Kopargaon.
I have been a strong student in academics and also actively participated in extracurricular activities.
Along with my academic progress, I have been involved in various personality development programs and sports. """


sentences = sent_tokenize(example_string)
print("Sentence Tokenization:\n", sentences)

words = word_tokenize(example_string)
print("\nWord Tokenization:\n", words)

nltk.download("stopwords")

from nltk.corpus import stopwords


worf_quote = "Sir, I protest. I am not a merry man!"
words_in_quote = word_tokenize(worf_quote)
print("\nWords in Quote:\n", words_in_quote)


stop_words = set(stopwords.words("english"))

filtered_list = [word for word in words_in_quote if word.casefold() not in stop_words]
print("\nFiltered Words (without stopwords):\n", filtered_list)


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

