"""
Sequence models for OUD prediction from tokenized EHR event sequences.

Every model shares the same shape of inputs:
  tokens   (B, T) int64      - vocab id per event (0=PAD, 1=UNK)
  numeric  (B, T, 3) float32 - [num_value_z, value_missing, log_delta_z] per event
  lengths  (B,) int64        - true (unpadded) sequence length per patient
  static   (B, S) float32    - one-hot demographics + z-scored year_of_birth
  delta_days (B, T) float32  - RAW elapsed days since previous event (T-LSTM only)
  graph_node_ids (B, T) long - graph_node_id per event, or -1 if not a graph
                               node (GNN models only)

and return raw logits (B,) for binary classification. All models route the
token+numeric encoding through an RNN/LSTM/GRU/T-LSTM, concatenate the final
hidden state with a small static-covariate MLP branch, and classify.
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class StaticMLP(nn.Module):
    """Small MLP over one-hot demographics + z-scored year_of_birth, kept as
    a separate branch rather than repeated into every timestep."""

    def __init__(self, static_dim, out_dim=32, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(static_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)
        )

    def forward(self, static):
        return self.net(static)


class Classifier(nn.Module):
    def __init__(self, in_dim, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------
# Plain RNN / LSTM / GRU
# ---------------------------------------------------------------------

class SimpleRNNModel(nn.Module):
    def __init__(self, vocab_size, static_dim, emb_dim=64, numeric_dim=3,
                 hidden_size=128, cell="LSTM", dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        rnn_cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell]
        self.rnn = rnn_cls(emb_dim + numeric_dim, hidden_size, batch_first=True)
        self.static_mlp = StaticMLP(static_dim, dropout=dropout)
        self.classifier = Classifier(hidden_size + 32, dropout=dropout)

    def forward(self, tokens, numeric, lengths, static, **_):
        emb = self.embedding(tokens)
        x = torch.cat([emb, numeric], dim=-1)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)
        last = out[torch.arange(x.size(0)), lengths - 1]
        return self.classifier(torch.cat([last, self.static_mlp(static)], dim=-1))


# ---------------------------------------------------------------------
# Attention-LSTM
# ---------------------------------------------------------------------

class AttentionLSTM(nn.Module):
    def __init__(self, vocab_size, static_dim, emb_dim=64, numeric_dim=3,
                 hidden_size=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim + numeric_dim, hidden_size, batch_first=True)
        self.attn = nn.Linear(hidden_size, 1)
        self.static_mlp = StaticMLP(static_dim, dropout=dropout)
        self.classifier = Classifier(hidden_size + 32, dropout=dropout)

    def forward(self, tokens, numeric, lengths, static, **_):
        emb = self.embedding(tokens)
        x = torch.cat([emb, numeric], dim=-1)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)  # (B, T, H)

        mask = torch.arange(out.size(1), device=tokens.device)[None, :] < lengths[:, None]
        scores = self.attn(out).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        context = (out * weights).sum(dim=1)
        return self.classifier(torch.cat([context, self.static_mlp(static)], dim=-1))


# ---------------------------------------------------------------------
# Time-Aware LSTM (Baytas et al., 2017)
# ---------------------------------------------------------------------

class TLSTMCell(nn.Module):
    """Decomposes the previous cell state into short/long-term components,
    discounts the short-term part by elapsed time, then runs a standard
    LSTM update on the time-adjusted cell state."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_decomp = nn.Linear(hidden_size, hidden_size)
        self.W_all = nn.Linear(input_size + hidden_size, hidden_size * 4)

    def forward(self, x, delta_t, h, c):
        c_short = torch.tanh(self.W_decomp(c))
        decay = 1.0 / torch.log(torch.e + delta_t.clamp(min=0).unsqueeze(-1))
        c_short_discounted = c_short * decay
        c_adj = c - c_short + c_short_discounted

        gates = self.W_all(torch.cat([x, h], dim=-1))
        i, f, o, g = gates.chunk(4, dim=-1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_new = f * c_adj + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class TLSTM(nn.Module):
    def __init__(self, vocab_size, static_dim, emb_dim=64, numeric_dim=3,
                 hidden_size=128, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.cell = TLSTMCell(emb_dim + numeric_dim, hidden_size)
        self.static_mlp = StaticMLP(static_dim, dropout=dropout)
        self.classifier = Classifier(hidden_size + 32, dropout=dropout)

    def forward(self, tokens, numeric, lengths, static, delta_days, **_):
        emb = self.embedding(tokens)
        x = torch.cat([emb, numeric], dim=-1)   # (B, T, F)
        batch, seq_len, _ = x.shape
        h = x.new_zeros(batch, self.hidden_size)
        c = x.new_zeros(batch, self.hidden_size)
        outputs = []
        for t in range(seq_len):
            h, c = self.cell(x[:, t, :], delta_days[:, t], h, c)
            outputs.append(h)
        outputs = torch.stack(outputs, dim=1)
        last = outputs[torch.arange(batch), lengths - 1]
        return self.classifier(torch.cat([last, self.static_mlp(static)], dim=-1))


# ---------------------------------------------------------------------
# GNN + LSTM / GNN + T-LSTM
#
# One small, fixed graph over the vocabulary's most common procedure/
# medication/diagnosis tokens (co-occurrence within a visit - see
# feature_engineering.py's build_code_graph / code_graph.json). A 2-layer
# GCN refines an embedding per graph node; each event's token embedding is
# ADDITIVELY corrected by its graph-refined embedding when that token is one
# of the graph's nodes (graph_node_ids >= 0), and left as a plain embedding
# otherwise - so the long tail of the full vocabulary still gets a normal
# embedding, while the most common codes also benefit from graph structure.
# ---------------------------------------------------------------------

class CodeGCN(nn.Module):
    """2-layer GCN (Kipf & Welling) over the fixed code co-occurrence graph.
    `adj` is the pre-computed, symmetric-normalized adjacency (see
    graph_utils.build_normalized_adjacency) - constant, not trained."""

    def __init__(self, num_graph_nodes, embed_dim, adj):
        super().__init__()
        self.embed = nn.Embedding(num_graph_nodes, embed_dim)
        self.register_buffer("adj", adj)
        self.lin1 = nn.Linear(embed_dim, embed_dim)
        self.lin2 = nn.Linear(embed_dim, embed_dim)

    def forward(self):
        h = self.embed.weight
        h = torch.relu(self.lin1(self.adj @ h))
        h = torch.relu(self.lin2(self.adj @ h))
        return h  # (num_graph_nodes, embed_dim)


class GNNTokenEmbedding(nn.Module):
    """Plain embedding over the full vocab, additively corrected by a
    graph-refined embedding for tokens that are graph nodes."""

    def __init__(self, vocab_size, emb_dim, adj):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        num_graph_nodes = adj.shape[0]
        self.gcn = CodeGCN(num_graph_nodes, emb_dim, adj)

    def forward(self, tokens, graph_node_ids):
        base = self.embedding(tokens)                                  # (B, T, D)
        graph_emb = self.gcn()                                         # (num_graph_nodes, D)
        valid = (graph_node_ids >= 0)
        gathered = graph_emb[graph_node_ids.clamp(min=0)]               # (B, T, D)
        return base + valid.unsqueeze(-1).float() * gathered


class GNNLSTM(nn.Module):
    def __init__(self, vocab_size, static_dim, adj, emb_dim=64, numeric_dim=3,
                 hidden_size=128, dropout=0.3):
        super().__init__()
        self.token_embedding = GNNTokenEmbedding(vocab_size, emb_dim, adj)
        self.rnn = nn.LSTM(emb_dim + numeric_dim, hidden_size, batch_first=True)
        self.static_mlp = StaticMLP(static_dim, dropout=dropout)
        self.classifier = Classifier(hidden_size + 32, dropout=dropout)

    def forward(self, tokens, numeric, lengths, static, graph_node_ids, **_):
        emb = self.token_embedding(tokens, graph_node_ids)
        x = torch.cat([emb, numeric], dim=-1)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)
        last = out[torch.arange(x.size(0)), lengths - 1]
        return self.classifier(torch.cat([last, self.static_mlp(static)], dim=-1))


class GNNTLSTM(nn.Module):
    def __init__(self, vocab_size, static_dim, adj, emb_dim=64, numeric_dim=3,
                 hidden_size=128, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.token_embedding = GNNTokenEmbedding(vocab_size, emb_dim, adj)
        self.cell = TLSTMCell(emb_dim + numeric_dim, hidden_size)
        self.static_mlp = StaticMLP(static_dim, dropout=dropout)
        self.classifier = Classifier(hidden_size + 32, dropout=dropout)

    def forward(self, tokens, numeric, lengths, static, delta_days, graph_node_ids, **_):
        emb = self.token_embedding(tokens, graph_node_ids)
        x = torch.cat([emb, numeric], dim=-1)
        batch, seq_len, _ = x.shape
        h = x.new_zeros(batch, self.hidden_size)
        c = x.new_zeros(batch, self.hidden_size)
        outputs = []
        for t in range(seq_len):
            h, c = self.cell(x[:, t, :], delta_days[:, t], h, c)
            outputs.append(h)
        outputs = torch.stack(outputs, dim=1)
        last = outputs[torch.arange(batch), lengths - 1]
        return self.classifier(torch.cat([last, self.static_mlp(static)], dim=-1))
