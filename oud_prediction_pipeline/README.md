# OUD Prediction from EHR Data

Trains 10 models (LogReg, RandomForest, XGBoost, RNN, LSTM, GRU,
Attention-LSTM, T-LSTM, GNN+LSTM, GNN+T-LSTM) on a long-format EHR CSV to
predict opioid use disorder (OUD), using DuckDB so a 100GB+ input file never
needs to fit in RAM.

## Setup

```bash
pip install -r requirements.txt
```

Place your dataset (long-format CSV: `patient_id, date, record_type,
code_system, code, value, units_of_measure, encounter_id, label, sex, race,
ethnicity, marital_status, year_of_birth`) in this folder as
`fixedcombined.csv`, or edit `CSV_PATH` at the top of
`feature_engineering.py`.

## Run

```bash
python3 feature_engineering.py   # the only step that touches the raw CSV
python3 train_models.py          # trains + saves all 10 models
```

`feature_engineering.py` streams the CSV through DuckDB (memory capped at
35GB by default, configurable via `MEM_LIMIT`; anything over the cap spills
to `./duckdb_tmp` on disk) and produces:

- `vocab.json`, `preprocess_stats.json` - vocabulary + normalization stats,
  fit on training patients only
- `patient_static.parquet` - one row per patient: demographics, label, event
  count, bucket assignment
- `sequences.parquet/` - tokenized event sequences, hash-bucketed by patient
  for out-of-core streaming during training
- `code_graph.json` - code co-occurrence graph for the GNN models
- `patient_level.parquet`, `code_vocab.json` - legacy top-K pivot features,
  used only by the tabular models (LogReg/RF/XGBoost)

`train_models.py` trains all 10 models and writes:

- `saved_models/` - every trained model (`.joblib` for the tabular models,
  `.pt` state dicts for the 7 neural models), plus the fitted
  scaler/encoders/config needed to reload them
- `model_results.json` - AUROC, AUPRC, accuracy, precision, recall, F1 for
  every model

## Design notes

- **Leakage guard**: diagnosis rows with an ICD-10 code starting `F11`
  (opioid use disorder) are stripped before any feature is computed.
- **Full vocabulary, event-level tokens**: every `(record_type, code)` seen
  at least `MIN_TOKEN_COUNT` times in training patients gets its own
  embedding id; each row is one token in a patient's true chronological
  sequence (not aggregated to one row per visit-day).
- **Train/val/test split** is by whole patient-hash-bucket (see `splits.py`,
  the single source of truth both scripts import), so vocabulary,
  normalization stats, and static-covariate encoding are all fit on training
  patients only.
- **Static covariates** (demographics) get their own small MLP branch,
  concatenated onto the sequence encoder's output, rather than being
  repeated into every timestep.
- **GNN+LSTM / GNN+T-LSTM**: a small, fixed co-occurrence graph over the
  ~300 most common procedure/medication/diagnosis tokens is refined with a
  2-layer GCN; the graph-refined embedding is added on top of a normal
  embedding, so the long tail of the vocabulary still trains normally while
  common codes also benefit from graph structure.
- **Early stopping** on validation AUPRC (more sensitive than AUROC to a
  rare positive class), plus dropout, weight decay, and gradient clipping.

## Files

| File | Purpose |
|---|---|
| `splits.py` | Deterministic train/val/test patient-bucket split (imported by both scripts) |
| `feature_engineering.py` | DuckDB pipeline: leakage guard, tokenization, vocab, graph |
| `graph_utils.py` | Code co-occurrence graph adjacency + token lookup |
| `dataset.py` | Streaming, bucketed PyTorch `Dataset` + static-covariate encoding |
| `models.py` | All 7 neural model architectures |
| `train_models.py` | Trains and saves all 10 models |
