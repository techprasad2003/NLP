# ============================================================
# Dependency Parsing & POS Tagging using spaCy
# ============================================================
# 🧩 INSTALL THESE COMMANDS FIRST (Run in CMD or Terminal):
# ------------------------------------------------------------
# pip install spacy
# python -m spacy download en_core_web_sm
# ============================================================


import spacy
from spacy import displacy

nlp = spacy.load("en_core_web_sm")

multiline_text = """
India is a vast and diverse country in South Asia, known for its rich cultural heritage, ancient history, and vibrant traditions. It is the world’s largest democracy and home to over 1.4 billion people, with hundreds of languages spoken across its many regions. India is famous for landmarks like the Taj Mahal, its colorful festivals, spiritual teachings like yoga, and a cuisine full of spices and flavors. From the snow-capped Himalayas in the north to the tropical beaches in the south, India’s geography is as varied as its culture. Today, it is also a rapidly growing economy with a strong presence in technology, science, and space exploration.
"""

multiline_doc = nlp(multiline_text)

for token in multiline_doc:
    print(
        f"""
TOKEN: {token.text}
=====
{token.tag_ = }
{token.head.text = }
{token.dep_ = }"""
    )

displacy.serve(multiline_doc, style="dep")
