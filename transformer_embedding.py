from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import tiktoken


class BasicTokenizer:
    # 基于空格的最小分词器，便于教学演示
    def __init__(self, corpus: List[str]) -> None:
        words = []
        for sent in corpus:
            words.extend([w for w in sent.lower().split() if w.strip()])
        unique = sorted(set(words))
        self.word_to_id = {"<pad>": 0, "<unk>": 1}
        for w in unique:
            if w not in self.word_to_id:
                self.word_to_id[w] = len(self.word_to_id)
        self.id_to_word = {i: w for w, i in self.word_to_id.items()}
        self.pad_id = self.word_to_id["<pad>"]
        self.unk_id = self.word_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.word_to_id)

    def encode(self, text: str) -> List[int]:
        return [self.word_to_id.get(w, self.unk_id) for w in text.lower().split() if w.strip()]


class TiktokenTokenizer:
    # 直接使用 tiktoken 的 BPE 分词
    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding = tiktoken.get_encoding(encoding_name)
        self.pad_id = self.encoding.n_vocab

    @property
    def vocab_size(self) -> int:
        return self.encoding.n_vocab + 1

    def encode(self, text: str) -> List[int]:
        return self.encoding.encode(text)


class TransformerEmbeddingModel(nn.Module):
    # 简化版 Transformer 语言模型，用于学习 token embedding
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        max_len: int = 64,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_len = max_len

        self.token_emb = nn.Embedding(vocab_size, embedding_dim)
        self.pos_emb = nn.Embedding(max_len, embedding_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (batch, seq)
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        positions = positions.expand(batch_size, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        x = self.encoder(x)
        return self.lm_head(x)

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        # 输出序列向量：对最后一层隐藏状态做平均
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        positions = positions.expand(batch_size, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        x = self.encoder(x)
        return x.mean(dim=1)


class TransformerEmbeddingWrapper:
    # 训练和调用的轻量封装，便于学习
    def __init__(
        self,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        max_len: int = 64,
        use_tiktoken: bool = False,
        encoding_name: str = "cl100k_base",
        device: Optional[str] = None,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_len = max_len
        self.use_tiktoken = use_tiktoken
        self.encoding_name = encoding_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer: BasicTokenizer | TiktokenTokenizer | None = None
        self.model: TransformerEmbeddingModel | None = None

    def _prepare_batch(self, sequences: List[List[int]],
                       pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # 将序列 padding 到统一长度，并生成 LM 训练标签
        batch_size = len(sequences)
        seq_len = min(self.max_len, max(len(s) for s in sequences))
        inputs = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
        targets = torch.full((batch_size, seq_len), -100, dtype=torch.long)

        for i, seq in enumerate(sequences):
            seq = seq[:seq_len]
            if len(seq) < 2:
                continue
            inputs[i, :len(seq) - 1] = torch.tensor(seq[:-1])
            targets[i, :len(seq) - 1] = torch.tensor(seq[1:])
        return inputs.to(self.device), targets.to(self.device)

    def fit(self, corpus: List[str], epochs: int = 50, lr: float = 1e-3) -> None:
        if not corpus:
            raise ValueError("corpus 不能为空")
        if self.use_tiktoken:
            self.tokenizer = TiktokenTokenizer(self.encoding_name)
        else:
            self.tokenizer = BasicTokenizer(corpus)

        vocab_size = self.tokenizer.vocab_size
        self.model = TransformerEmbeddingModel(
            vocab_size=vocab_size,
            embedding_dim=self.embedding_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            max_len=self.max_len,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

        sequences = [self.tokenizer.encode(s) for s in corpus]
        pad_id = self.tokenizer.pad_id
        self.model.train()
        for _ in range(epochs):
            inputs, targets = self._prepare_batch(sequences, pad_id)
            logits = self.model(inputs)
            loss = loss_fn(logits.view(-1, vocab_size), targets.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def encode(self, text: str) -> np.ndarray:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("模型尚未训练")
        ids = self.tokenizer.encode(text)
        if not ids:
            return np.zeros(self.embedding_dim, dtype=np.float32)
        ids = ids[:self.max_len]
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        self.model.eval()
        with torch.no_grad():
            vec = self.model.encode(input_ids)[0]
        return vec.cpu().numpy()

    def get_word_vector(self, word: str) -> np.ndarray:
        # 仅适用于 BasicTokenizer
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("模型尚未训练")
        if not isinstance(self.tokenizer, BasicTokenizer):
            raise RuntimeError("tiktoken 模式下不支持按词取向量")
        token_id = self.tokenizer.word_to_id.get(word.lower(), self.tokenizer.unk_id)
        with torch.no_grad():
            vec = self.model.token_emb.weight[token_id]
        return vec.cpu().numpy()


def demo_transformer() -> None:
    # Transformer 版本示例
    if torch is None:
        print("未安装 pytorch，跳过 Transformer 示例")
        return
    corpus = [
        "苹果 喜欢 吃 水果",
        "香蕉 也是 水果",
        "我 喜欢 吃 苹果",
        "他 不 喜欢 香蕉",
        "水果 很 健康",
    ]
    model = TransformerEmbeddingWrapper(
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
        max_len=16,
        use_tiktoken=False,
    )
    model.fit(corpus, epochs=80, lr=1e-3)
    print("Transformer 句子向量:", model.encode("我 喜欢 水果")[:5])
    print("Transformer 词向量:", model.get_word_vector("苹果")[:5])
