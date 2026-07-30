"""
Utilities for the code co-occurrence graph (code_graph.json, produced by
feature_engineering.py) that backs the GNN+LSTM / GNN+T-LSTM models.

The graph is capped at N_GRAPH_NODES nodes (see feature_engineering.py), so a
dense adjacency matrix is fine even though the full token vocabulary (and the
raw EHR file) is huge.
"""

import json
import numpy as np
import torch


def load_code_graph(path="code_graph.json"):
    return json.load(open(path))


def build_normalized_adjacency(graph, device="cpu"):
    """Symmetric-normalized adjacency with self-loops: D^-1/2 (A + I) D^-1/2,
    as in Kipf & Welling's GCN."""
    n = len(graph["nodes"])
    A = torch.eye(n)
    for e in graph["edges"]:
        w = float(e["weight"])
        A[e["src"], e["dst"]] = w
        A[e["dst"], e["src"]] = w

    deg = A.sum(dim=1)
    d_inv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
    D_inv_sqrt = torch.diag(d_inv_sqrt)
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt
    return A_hat.to(device)


def build_vocab_to_graph_node(graph, vocab_size):
    """
    A length-vocab_size int array mapping token_id -> graph_node_id, or -1
    for tokens that aren't one of the graph's nodes (non-code tokens like
    vitals/encounters, or code tokens outside the top-N_GRAPH_NODES cutoff).
    Used to vectorize "which events get a GCN-refined embedding" per batch:
    graph_node_ids = vocab_to_graph_node[token_ids] (numpy fancy indexing).
    """
    lookup = np.full(vocab_size, -1, dtype=np.int64)
    for node in graph["nodes"]:
        tid = node["token_id"]
        if tid < vocab_size:
            lookup[tid] = node["graph_node_id"]
    return lookup
