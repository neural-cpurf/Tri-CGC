"""SMILES tokenizer and TextCNN encoder."""

from collections import OrderedDict
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmilesTokenizer:
    """Regex-based SMILES tokenizer with vocabulary building and OOV handling."""

    def __init__(self, vocab=None, max_len=200):
        if vocab is None:
            self.vocab = OrderedDict({"<pad>": 0, "<unk>": 1})
        else:
            self.vocab = vocab

        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        self.max_len = max_len

        # Schwaller et al. SMILES tokenization regex
        self.pattern = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
        self.regex = re.compile(self.pattern)

    def tokenize_smiles(self, smiles):
        return [token for token in self.regex.findall(smiles)]

    def build_vocab(self, smiles_list):
        """Scan the dataset and build the token vocabulary."""
        print("Building SMILES vocabulary...")
        unique_tokens = set()
        for smi in smiles_list:
            tokens = self.tokenize_smiles(smi)
            unique_tokens.update(tokens)

        start_idx = len(self.vocab)
        for i, token in enumerate(sorted(list(unique_tokens))):
            if token not in self.vocab:
                self.vocab[token] = start_idx + i

        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        print(f"Vocabulary built. Size: {len(self.vocab)} | Sample tokens: {list(self.vocab.keys())[:12]}")
        return self.vocab

    def encode(self, smiles_list):
        """Convert a list of SMILES into a padded LongTensor."""
        token_matrix = []
        for smi in smiles_list:
            tokens = self.tokenize_smiles(smi)
            ids = [self.vocab.get(token, self.vocab["<unk>"]) for token in tokens]

            if len(ids) > self.max_len:
                ids = ids[: self.max_len]
            else:
                ids += [self.vocab["<pad>"]] * (self.max_len - len(ids))

            token_matrix.append(ids)

        return torch.tensor(token_matrix, dtype=torch.long)


class SmilesTextCNN(nn.Module):
    """1D-CNN over tokenized SMILES with multiple kernel sizes."""

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        output_dim=128,
        kernel_sizes=(3, 4, 5),
        num_filters=64,
        dropout=0.3,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=k,
            )
            for k in kernel_sizes
        ])

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), output_dim)
        self.output_dim = output_dim

    def forward(self, x):
        embed = self.embedding(x)
        embed = embed.permute(0, 2, 1)

        conved = [
            F.max_pool1d(F.relu(conv(embed)), conv(embed).shape[2]).squeeze(2)
            for conv in self.convs
        ]

        cat = torch.cat(conved, dim=1)
        cat = self.dropout(cat)
        return self.fc(cat)
