# retrieval/utils.py
import json
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')


def split_sentences(text):
    return nltk.sent_tokenize(text)

def load_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
