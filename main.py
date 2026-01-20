from typing import Dict, List

import numpy as np

from transformer_embedding import demo_transformer


class SimpleEmbeddingModel:
    # 绠€鏄撹瘝鍚戦噺锛氬叡鐜扮煩闃?-> PPMI -> SVD

    def __init__(self, window_size: int = 2, embedding_dim: int = 50) -> None:
        self.window_size = window_size
        self.embedding_dim = embedding_dim
        self.word_to_id: Dict[str, int] = {}
        self.id_to_word: Dict[int, str] = {}
        self.embeddings: np.ndarray | None = None

    def _tokenize(self, text: str) -> List[str]:
        # 杩欓噷鐢ㄦ渶绠€鍗曠殑绌烘牸鍒嗚瘝锛屼究浜庣悊瑙?        return [w for w in text.lower().split() if w.strip()]

    def _build_vocab(self, corpus: List[str]) -> None:
        # 鏋勫缓璇嶈〃鍜岃瘝鍒癷d鏄犲皠
        words = []
        for sent in corpus:
            words.extend(self._tokenize(sent))
        unique = sorted(set(words))
        self.word_to_id = {w: i for i, w in enumerate(unique)}
        self.id_to_word = {i: w for w, i in self.word_to_id.items()}

    def _build_cooccurrence(self, corpus: List[str]) -> np.ndarray:
        # 缁熻婊戝姩绐楀彛鍐呯殑鍏辩幇娆℃暟
        vocab_size = len(self.word_to_id)
        cooc = np.zeros((vocab_size, vocab_size), dtype=np.float64)
        for sent in corpus:
            tokens = self._tokenize(sent)
            ids = [self.word_to_id[t] for t in tokens]
            for i, center_id in enumerate(ids):
                left = max(0, i - self.window_size)
                right = min(len(ids), i + self.window_size + 1)
                for j in range(left, right):
                    if i == j:
                        continue
                    context_id = ids[j]
                    cooc[center_id, context_id] += 1.0
        return cooc

    def _ppmi(self, cooc: np.ndarray) -> np.ndarray:
        # PPMI: 灏?PMI 鐨勮礋鍊兼埅鏂负 0
        total = cooc.sum()
        sum_rows = cooc.sum(axis=1, keepdims=True)
        sum_cols = cooc.sum(axis=0, keepdims=True)
        eps = 1e-8
        pmi = np.log((cooc * total + eps) / (sum_rows * sum_cols + eps))
        ppmi = np.maximum(pmi, 0.0)
        return ppmi

    def fit(self, corpus: List[str]) -> None:
        # 璁粌锛氳瘝琛?-> 鍏辩幇 -> PPMI -> SVD
        if not corpus:
            raise ValueError("corpus 涓嶈兘涓虹┖")
        self._build_vocab(corpus)
        cooc = self._build_cooccurrence(corpus)
        ppmi = self._ppmi(cooc)
        # 鍙栧墠 embedding_dim 缁翠綔涓鸿瘝鍚戦噺
        u, s, _vt = np.linalg.svd(ppmi, full_matrices=False)
        dim = min(self.embedding_dim, u.shape[1])
        self.embeddings = u[:, :dim] * np.sqrt(s[:dim])

    def get_vector(self, word: str) -> np.ndarray:
        # 鑾峰彇鍗曡瘝鍚戦噺锛屾湭鐧诲綍璇嶈繑鍥為浂鍚戦噺
        if self.embeddings is None:
            raise RuntimeError("妯″瀷灏氭湭璁粌")
        word = word.lower()
        if word not in self.word_to_id:
            return np.zeros(self.embeddings.shape[1], dtype=np.float64)
        return self.embeddings[self.word_to_id[word]]

    def encode(self, text: str) -> np.ndarray:
        # 绠€鍗曞彞鍚戦噺锛氬彇璇嶅悜閲忓钩鍧?        if self.embeddings is None:
            raise RuntimeError("妯″瀷灏氭湭璁粌")
        tokens = self._tokenize(text)
        if not tokens:
            return np.zeros(self.embeddings.shape[1], dtype=np.float64)
        vectors = [self.get_vector(t) for t in tokens]
        return np.mean(vectors, axis=0)

    def similarity(self, word_a: str, word_b: str) -> float:
        # 浣欏鸡鐩镐技搴?        vec_a = self.get_vector(word_a)
        vec_b = self.get_vector(word_b)
        denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) + 1e-8
        return float(np.dot(vec_a, vec_b) / denom)


def demo() -> None:
    # 绀轰緥璇枡锛堢敤绌烘牸鍒嗚瘝锛?    corpus = [
        "鑻规灉 鍠滄 鍚?姘存灉",
        "棣欒晧 涔熸槸 姘存灉",
        "鎴?鍠滄 鍚?鑻规灉",
        "浠?涓?鍠滄 棣欒晧",
        "姘存灉 寰?鍋ュ悍",
    ]
    model = SimpleEmbeddingModel(window_size=2, embedding_dim=20)
    model.fit(corpus)

    # 鎵撳嵃閮ㄥ垎缁撴灉
    print("鑻规灉 鍚戦噺:", model.get_vector("鑻规灉")[:5])
    print("棣欒晧 鍚戦噺:", model.get_vector("棣欒晧")[:5])
    print("鑻规灉-棣欒晧 鐩镐技搴?", model.similarity("鑻规灉", "棣欒晧"))
    print("鍙ュ瓙 鍚戦噺:", model.encode("鎴?鍠滄 姘存灉")[:5])


if __name__ == "__main__":
    demo()
    demo_transformer()
