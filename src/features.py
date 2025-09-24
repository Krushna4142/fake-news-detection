from typing import List
import numpy as np
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec


@dataclass
class FeatureExtractor:
    name: str
    model: object

    def fit(self, texts: List[str]):
        if self.name == 'tfidf':
            try:
                self.model.fit(texts)
            except ValueError:
                # Fallback for very small datasets: relax pruning
                from sklearn.feature_extraction.text import TfidfVectorizer
                self.model = TfidfVectorizer(
                    max_features=30000,
                    ngram_range=(1,2),
                    sublinear_tf=True,
                    max_df=1.0,
                    min_df=1,
                )
                self.model.fit(texts)
        elif self.name == 'word2vec':
            tokens = [t.split() for t in texts]
            self.model.build_vocab(tokens)
            self.model.train(tokens, total_examples=len(tokens), epochs=10)
        elif self.name == 'bert_embed':
            pass
        return self

    def transform(self, texts: List[str]):
        if self.name == 'tfidf':
            return self.model.transform(texts)
        elif self.name == 'word2vec':
            # average word vectors
            def avg_vec(s):
                toks = s.split()
                vecs = [self.model.wv[t] for t in toks if t in self.model.wv]
                if not vecs:
                    return np.zeros(self.model.vector_size)
                return np.mean(vecs, axis=0)
            X = np.vstack([avg_vec(t) for t in texts])
            return X
        elif self.name == 'bert_embed':
            emb = self.model.encode(texts, convert_to_numpy=True)
            return emb


def get_feature_extractor(name: str = 'tfidf') -> FeatureExtractor:
    if name == 'tfidf':
        vec = TfidfVectorizer(
            max_features=80000,
            ngram_range=(1,3),
            sublinear_tf=True,
            max_df=0.9,
            min_df=2,
        )
        return FeatureExtractor(name='tfidf', model=vec)
    elif name == 'word2vec':
        w2v = Word2Vec(vector_size=200, window=5, min_count=2, workers=2)
        return FeatureExtractor(name='word2vec', model=w2v)
    elif name == 'bert_embed':
        try:
            from sentence_transformers import SentenceTransformer  # lazy import to avoid heavy deps unless selected
        except ImportError as e:
            raise ImportError(
                "BERT embeddings require 'sentence-transformers' (and PyTorch). Install with: pip install sentence-transformers torch"
            ) from e
        st_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        return FeatureExtractor(name='bert_embed', model=st_model)
    else:
        raise ValueError(f'Unknown feature extractor: {name}')
