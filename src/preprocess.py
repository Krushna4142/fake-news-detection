import re
import string
from typing import List, Callable

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

class Preprocessor:
    """Picklable text preprocessor implementing stopword removal, lemmatization, stemming, punctuation removal."""

    def __init__(self, stopword_lang: str = 'english', use_lemma: bool = True, use_stem: bool = False):
        self.stopword_lang = stopword_lang
        self.use_lemma = use_lemma
        self.use_stem = use_stem
        # Initialize resources at construction time
        self._sw = set(stopwords.words(stopword_lang))
        self._lemmatizer = WordNetLemmatizer()
        self._stemmer = PorterStemmer()
        self._punct_tbl = str.maketrans('', '', string.punctuation)

    def process(self, texts: List[str]) -> List[str]:
        processed = []
        for t in texts:
            if t is None:
                t = ''
            x = t.lower()
            x = re.sub(r'http\S+|www\S+', ' ', x)
            x = re.sub(r'\d+', ' ', x)
            x = x.translate(self._punct_tbl)
            tokens = x.split()
            tokens = [tok for tok in tokens if tok not in self._sw]
            if self.use_lemma:
                tokens = [self._lemmatizer.lemmatize(tok) for tok in tokens]
            if self.use_stem:
                tokens = [self._stemmer.stem(tok) for tok in tokens]
            processed.append(' '.join(tokens))
        return processed

    # Make the preprocessor callable like a function for backward compatibility
    def __call__(self, texts: List[str]) -> List[str]:
        return self.process(texts)


def build_preprocessor(stopword_lang: str = 'english', use_lemma: bool = True, use_stem: bool = False) -> Preprocessor:
    return Preprocessor(stopword_lang=stopword_lang, use_lemma=use_lemma, use_stem=use_stem)
