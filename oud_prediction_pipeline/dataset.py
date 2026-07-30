"""
Streams tokenized patient event sequences for the deep models without ever
holding the whole dataset in RAM. sequences.parquet/ is hash-bucketed by
patient_id (patient_bucket=0/, patient_bucket=1/, ...); each bucket file is
small enough to load fully, so a "unit of work" here is one bucket, not the
whole dataset. Splitting train/test by whole buckets (see splits.py) keeps
all of a patient's events on one side (no leakage).

Also handles the static-covariate branch: patient_static.parquet is one row
per patient (small, regardless of raw file size), so it's loaded and one-hot
/ z-score encoded entirely in memory - fit on TRAINING patients only, then
applied to every patient.
"""

import duckdb
import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset

CAT_COLS = ["sex", "race", "ethnicity", "marital_status"]


def load_patient_static(path="patient_static.parquet"):
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{path}')").fetchdf()
    return df.set_index("patient_id")


def fit_static_encoder(static_df, train_patient_ids, cat_cols=CAT_COLS):
    """Fit categorical value lists + year_of_birth mean/std on TRAINING
    patients only (mirrors the vocab/value-stat fitting in
    feature_engineering.py - no val/test leakage into preprocessing)."""
    train_df = static_df.loc[static_df.index.intersection(train_patient_ids)]
    cat_maps = {}
    for col in cat_cols:
        vals = train_df[col].fillna("Unknown").astype(str)
        cat_maps[col] = sorted(vals.unique().tolist())
    mean = train_df["year_of_birth"].mean()
    std = train_df["year_of_birth"].std() or 1.0
    return cat_maps, {"year_of_birth_mean": float(mean), "year_of_birth_std": float(std) or 1.0}


def encode_static(static_df, cat_cols, cat_maps, num_stats):
    """One-hot the categoricals (train-fit category lists; unseen values get
    all-zero dummies) + z-score year_of_birth, for every patient in static_df."""
    df = static_df.copy()
    frames = []
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown").astype(str)
        cats = cat_maps[col]
        dummies = pd.DataFrame(
            {f"{col}={c}": (df[col] == c).astype(np.float32) for c in cats}, index=df.index
        )
        frames.append(dummies)
    yob_mean = num_stats["year_of_birth_mean"]
    yob_std = num_stats["year_of_birth_std"] or 1.0
    yob_z = (df["year_of_birth"] - yob_mean) / yob_std
    frames.append(pd.DataFrame({"year_of_birth_z": yob_z.astype(np.float32)}, index=df.index))
    return pd.concat(frames, axis=1).fillna(0.0)


class BucketedSequenceDataset(IterableDataset):
    def __init__(self, parquet_dir, buckets, static_encoded, max_seq_len=512,
                 batch_size=64, shuffle=True, vocab_to_graph_node=None):
        self.parquet_dir = parquet_dir
        self.buckets = list(buckets)
        self.static_encoded = static_encoded              # DataFrame indexed by patient_id
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.vocab_to_graph_node = vocab_to_graph_node    # None, or np.array[vocab_size] (GNN only)

    def _bucket_path(self, b):
        return f"{self.parquet_dir}/patient_bucket={b}/*.parquet"

    def __iter__(self):
        con = duckdb.connect()
        buckets = list(self.buckets)
        if self.shuffle:
            np.random.shuffle(buckets)

        for b in buckets:
            df = con.execute(f"SELECT * FROM read_parquet('{self._bucket_path(b)}')").fetchdf()
            if df.empty:
                continue
            df = df.sort_values(["patient_id", "t_idx"])
            patients = [g for _, g in df.groupby("patient_id", sort=False)]
            if self.shuffle:
                np.random.shuffle(patients)

            for i in range(0, len(patients), self.batch_size):
                yield self._make_batch(patients[i:i + self.batch_size])

    def _make_batch(self, chunk):
        tokens, numeric, deltas, labels, lengths, pids = [], [], [], [], [], []
        for g in chunk:
            g = g.tail(self.max_seq_len)   # keep only the most recent events (recency window)
            tokens.append(g["token_id"].to_numpy(dtype=np.int64))
            numeric.append(np.stack([
                g["num_value_z"].fillna(0.0).to_numpy(dtype=np.float32),
                g["value_missing"].to_numpy(dtype=np.float32),
                g["log_delta_z"].fillna(0.0).to_numpy(dtype=np.float32),
            ], axis=-1))
            deltas.append(g["delta_days"].to_numpy(dtype=np.float32))
            labels.append(float(g["label"].iloc[0]))
            lengths.append(len(g))
            pids.append(g["patient_id"].iloc[0])

        max_len = max(lengths)
        n = len(tokens)
        tok_pad = np.zeros((n, max_len), dtype=np.int64)
        num_pad = np.zeros((n, max_len, 3), dtype=np.float32)
        dt_pad = np.zeros((n, max_len), dtype=np.float32)
        for i in range(n):
            L = lengths[i]
            tok_pad[i, :L] = tokens[i]
            num_pad[i, :L] = numeric[i]
            dt_pad[i, :L] = deltas[i]

        static_arr = self.static_encoded.reindex(pids).fillna(0.0).to_numpy(dtype=np.float32)

        batch = {
            "tokens": torch.tensor(tok_pad),
            "numeric": torch.tensor(num_pad),
            "delta_days": torch.tensor(dt_pad),
            "lengths": torch.tensor(lengths, dtype=torch.long),
            "static": torch.tensor(static_arr),
            "labels": torch.tensor(labels, dtype=torch.float32),
        }
        if self.vocab_to_graph_node is not None:
            batch["graph_node_ids"] = torch.tensor(
                self.vocab_to_graph_node[tok_pad], dtype=torch.long
            )
        return batch
