"""
Trains: LogisticRegression, RandomForest, XGBoost (patient_level.parquet -
        legacy top-K pivot features)
     +  RNN, LSTM, GRU, AttentionLSTM, TLSTM, GNN_LSTM, GNN_TLSTM
        (tokenized event sequences from sequences.parquet/, full vocabulary,
        static-covariate branch, AUPRC-based early stopping)

Run feature_engineering.py first.
"""

import json
import os
import duckdb
import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from splits import get_bucket_splits, N_BUCKETS
from models import SimpleRNNModel, AttentionLSTM, TLSTM, GNNLSTM, GNNTLSTM
from dataset import (
    BucketedSequenceDataset, load_patient_static, fit_static_encoder,
    encode_static, CAT_COLS,
)
from graph_utils import load_code_graph, build_normalized_adjacency, build_vocab_to_graph_node

MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

TRAIN_BUCKETS, VAL_BUCKETS, TEST_BUCKETS = get_bucket_splits(N_BUCKETS)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_EPOCHS = 40
PATIENCE = 6             # epochs of no val-AUPRC improvement before stopping
GRAD_CLIP_NORM = 5.0
BATCH_SIZE = 64
MAX_SEQ_LEN = 512         # keep only the most recent N events per patient
EMB_DIM = 64
HIDDEN_SIZE = 128
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-5


def compute_metrics(y_true, y_prob, threshold=0.5):
    """AUROC, AUPRC, accuracy, precision, recall, F1 from true labels + predicted probabilities."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    has_both_classes = len(set(y_true)) > 1
    return {
        "auroc": roc_auc_score(y_true, y_prob) if has_both_classes else float("nan"),
        "auprc": average_precision_score(y_true, y_prob) if has_both_classes else float("nan"),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


# ---------------------------------------------------------------------
# 1. Tabular models on patient_level.parquet (legacy top-K pivot features)
# ---------------------------------------------------------------------

def run_traditional_models():
    con = duckdb.connect()
    df = con.execute("SELECT * FROM read_parquet('patient_level.parquet')").fetchdf()

    cat_cols = [c for c in ["sex", "race", "ethnicity", "marital_status"] if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols, dummy_na=True)

    y = df["label"].astype(int).to_numpy()
    drop_cols = [c for c in ["patient_id", "label", "first_visit", "last_visit"] if c in df.columns]
    X = df.drop(columns=drop_cols).select_dtypes("number").fillna(0)
    joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "patient_level_feature_names.joblib"))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))

    results = {}

    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_train_s, y_train)
    results["LogisticRegression"] = compute_metrics(y_test, lr.predict_proba(X_test_s)[:, 1])
    joblib.dump(lr, os.path.join(MODEL_DIR, "logistic_regression.joblib"))

    rf = RandomForestClassifier(
        n_estimators=300, n_jobs=-1, class_weight="balanced", random_state=42
    )
    rf.fit(X_train, y_train)
    results["RandomForest"] = compute_metrics(y_test, rf.predict_proba(X_test)[:, 1])
    joblib.dump(rf, os.path.join(MODEL_DIR, "random_forest.joblib"))

    X_tr2, X_val2, y_tr2, y_val2 = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    pos = max(int(y_tr2.sum()), 1)
    neg = len(y_tr2) - pos
    xgb_clf = xgb.XGBClassifier(
        n_estimators=1000, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=neg / pos, eval_metric="auc", n_jobs=-1,
        early_stopping_rounds=20,
    )
    xgb_clf.fit(X_tr2, y_tr2, eval_set=[(X_val2, y_val2)], verbose=False)
    results["XGBoost"] = compute_metrics(y_test, xgb_clf.predict_proba(X_test)[:, 1])
    joblib.dump(xgb_clf, os.path.join(MODEL_DIR, "xgboost.joblib"))

    for name, m in results.items():
        print(f"{name}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} acc={m['accuracy']:.4f} "
              f"precision={m['precision']:.4f} recall={m['recall']:.4f} f1={m['f1']:.4f}")
    return results


# ---------------------------------------------------------------------
# 2. Sequence models on tokenized event sequences
# ---------------------------------------------------------------------

def _evaluate(model, ds, is_tlstm):
    model.eval()
    all_y, all_p = [], []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=None):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch)
            all_p.extend(torch.sigmoid(logits).cpu().numpy())
            all_y.extend(labels.cpu().numpy())
    if len(set(all_y)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan"), "accuracy": float("nan"),
                "precision": float("nan"), "recall": float("nan"), "f1": float("nan")}
    return compute_metrics(all_y, all_p)


def train_sequence_model(model, name, static_encoded, is_tlstm=False, pos_weight=None,
                          vocab_to_graph_node=None, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    train_ds = BucketedSequenceDataset("sequences.parquet", TRAIN_BUCKETS, static_encoded,
                                        max_seq_len=MAX_SEQ_LEN, batch_size=BATCH_SIZE,
                                        vocab_to_graph_node=vocab_to_graph_node)
    val_ds = BucketedSequenceDataset("sequences.parquet", VAL_BUCKETS, static_encoded,
                                      max_seq_len=MAX_SEQ_LEN, batch_size=BATCH_SIZE, shuffle=False,
                                      vocab_to_graph_node=vocab_to_graph_node)
    test_ds = BucketedSequenceDataset("sequences.parquet", TEST_BUCKETS, static_encoded,
                                       max_seq_len=MAX_SEQ_LEN, batch_size=BATCH_SIZE, shuffle=False,
                                       vocab_to_graph_node=vocab_to_graph_node)

    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    pw = torch.tensor(pos_weight, device=DEVICE) if pos_weight is not None else None
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)

    best_val_auprc = -1.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        model.train()
        total_loss, n_batches = 0.0, 0
        for batch in DataLoader(train_ds, batch_size=None):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            opt.zero_grad()
            logits = model(**batch)
            loss = loss_fn(logits, labels)
            loss.backward()
            # T-LSTM/GNN-T-LSTM unroll their own per-timestep loop rather than
            # using cuDNN's fused kernels, so they're more prone to exploding
            # gradients over long event sequences - clip to keep training stable.
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            opt.step()
            total_loss += loss.item()
            n_batches += 1

        val_metrics = _evaluate(model, val_ds, is_tlstm)
        val_auprc = val_metrics["auprc"]
        print(f"[{name}] epoch {epoch + 1}/{max_epochs} "
              f"train_loss={total_loss / max(n_batches, 1):.4f} "
              f"val_auroc={val_metrics['auroc']:.4f} val_auprc={val_auprc:.4f} "
              f"val_recall={val_metrics['recall']:.4f}")

        # early stopping on validation AUPRC - more sensitive than AUROC to
        # the positive class under heavy imbalance, which matches what we
        # actually care about for a rare-event label like this
        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"[{name}] early stopping at epoch {epoch + 1} (best val_auprc={best_val_auprc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = _evaluate(model, test_ds, is_tlstm)
    print(f"[{name}] test: AUROC={test_metrics['auroc']:.4f} AUPRC={test_metrics['auprc']:.4f} "
          f"acc={test_metrics['accuracy']:.4f} precision={test_metrics['precision']:.4f} "
          f"recall={test_metrics['recall']:.4f} f1={test_metrics['f1']:.4f} "
          f"(best val AUPRC = {best_val_auprc:.4f})")

    torch.save(model.state_dict(), os.path.join(MODEL_DIR, f"{name}.pt"))
    return test_metrics


def run_all_sequence_models():
    vocab = json.load(open("vocab.json"))
    vocab_size = max(vocab["token_to_id"].values()) + 1 if vocab["token_to_id"] else 2

    static_raw = load_patient_static("patient_static.parquet")
    train_patient_ids = static_raw.index[static_raw["patient_bucket"].isin(TRAIN_BUCKETS)]
    cat_maps, num_stats = fit_static_encoder(static_raw, train_patient_ids, CAT_COLS)
    static_encoded = encode_static(static_raw, CAT_COLS, cat_maps, num_stats)
    static_dim = static_encoded.shape[1]

    json.dump({"cat_maps": cat_maps, "num_stats": num_stats},
              open(os.path.join(MODEL_DIR, "static_encoder.json"), "w"))
    joblib.dump(list(static_encoded.columns), os.path.join(MODEL_DIR, "static_feature_names.joblib"))

    train_labels = static_raw.loc[train_patient_ids, "label"].astype(int)
    pos = max(int(train_labels.sum()), 1)
    neg = max(len(train_labels) - pos, 1)
    pos_weight = neg / pos
    print(f"Training label balance: {neg} negative / {pos} positive patients "
          f"-> pos_weight={pos_weight:.2f}")

    json.dump({
        "vocab_size": vocab_size, "static_dim": static_dim, "emb_dim": EMB_DIM,
        "hidden_size": HIDDEN_SIZE, "dropout": DROPOUT, "max_seq_len": MAX_SEQ_LEN,
    }, open(os.path.join(MODEL_DIR, "sequence_model_config.json"), "w"))

    graph = load_code_graph("code_graph.json")
    adj = build_normalized_adjacency(graph, device=DEVICE)
    vocab_to_graph_node = build_vocab_to_graph_node(graph, vocab_size)

    results = {}
    common = dict(static_dim=static_dim, emb_dim=EMB_DIM, hidden_size=HIDDEN_SIZE, dropout=DROPOUT)

    results["RNN"] = train_sequence_model(
        SimpleRNNModel(vocab_size, cell="RNN", **common), "RNN", static_encoded,
        pos_weight=pos_weight)
    results["LSTM"] = train_sequence_model(
        SimpleRNNModel(vocab_size, cell="LSTM", **common), "LSTM", static_encoded,
        pos_weight=pos_weight)
    results["GRU"] = train_sequence_model(
        SimpleRNNModel(vocab_size, cell="GRU", **common), "GRU", static_encoded,
        pos_weight=pos_weight)
    results["AttentionLSTM"] = train_sequence_model(
        AttentionLSTM(vocab_size, **common), "AttentionLSTM", static_encoded,
        pos_weight=pos_weight)
    results["TLSTM"] = train_sequence_model(
        TLSTM(vocab_size, **common), "TLSTM", static_encoded,
        is_tlstm=True, pos_weight=pos_weight)
    results["GNN_LSTM"] = train_sequence_model(
        GNNLSTM(vocab_size, adj=adj, **common), "GNN_LSTM", static_encoded,
        pos_weight=pos_weight, vocab_to_graph_node=vocab_to_graph_node)
    results["GNN_TLSTM"] = train_sequence_model(
        GNNTLSTM(vocab_size, adj=adj, **common), "GNN_TLSTM", static_encoded,
        is_tlstm=True, pos_weight=pos_weight, vocab_to_graph_node=vocab_to_graph_node)

    return results


if __name__ == "__main__":
    print("=== Traditional models (LogReg / RandomForest / XGBoost) ===")
    trad_results = run_traditional_models()

    print("\n=== Sequence models (RNN / LSTM / GRU / AttentionLSTM / TLSTM / GNN_LSTM / GNN_TLSTM) ===")
    seq_results = run_all_sequence_models()

    all_results = {**trad_results, **seq_results}
    json.dump(all_results, open("model_results.json", "w"), indent=2)
    print("\nSaved all results to model_results.json")
    print(f"Saved all trained models to {MODEL_DIR}/")
    print(json.dumps(all_results, indent=2))
