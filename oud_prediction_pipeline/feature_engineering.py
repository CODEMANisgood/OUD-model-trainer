"""
Feature engineering for a large long-format EHR CSV (fixedcombined.csv), using
DuckDB so the file is never loaded into RAM. This version adopts the
techniques from train_oud_lstm.py:

  - LEAKAGE GUARD: drops every diagnosis row whose ICD-10 code starts with
    "F11" (opioid use disorder) before anything else is computed. A
    label==1 patient's raw sequence otherwise ends with the very diagnosis
    event being predicted - trivial target leakage.
  - FULL VOCABULARY, event-level tokens: instead of a top-K multi-hot pivot,
    every (record_type, code) combination that appears >= MIN_TOKEN_COUNT
    times in TRAINING patients gets its own vocabulary id. Every row becomes
    one token in a patient's chronological event sequence (not aggregated
    to one row per visit-day).
  - Vocabulary + normalization stats are fit on TRAINING patients only
    (via splits.py's bucket assignment), never on val/test.
  - min_events filter: drops patients with too few remaining events.

Outputs:
  vocab.json                - token -> id mapping (fit on train patients)
  preprocess_stats.json      - value/delta normalization stats (train-fit)
  patient_static.parquet     - one row per surviving patient: demographics,
                               label, event count, bucket assignment
  sequences.parquet/         - tokenized event sequences, hash-bucketed by
                               patient for out-of-core streaming at train time
  code_graph.json            - code co-occurrence graph over the most common
                               procedure/medication/diagnosis tokens, for the
                               GNN+LSTM / GNN+T-LSTM models

  (legacy, kept only for the tabular models LogReg/RF/XGBoost)
  code_vocab.json, patient_level.parquet
"""

import json
import duckdb
import pandas as pd

from splits import get_bucket_splits, N_BUCKETS

CSV_PATH = "fixedcombined.csv"
MEM_LIMIT = "35GB"     # DuckDB RAM cap - anything beyond this spills to TMP_DIR on disk
THREADS = 4
TMP_DIR = "./duckdb_tmp"

OUD_LEAKAGE_PREFIX = "F11"    # ICD-10 opioid use disorder - the leakage guard
MIN_EVENTS = 2                 # drop patients with fewer remaining events
MIN_TOKEN_COUNT = 5            # min occurrences (in train patients) to enter vocab
N_GRAPH_NODES = 300            # cap on GNN graph size (dense adjacency stays small)
GRAPH_RECORD_TYPES = ("procedure", "medication_ingredient", "diagnosis")

# legacy top-K pivot, used only by the tabular models (LogReg/RF/XGBoost)
TOP_K_PROC = 150
TOP_K_MED = 150
TOP_K_DIAG = 100
VITAL_MAP = {
    "8867-4": "heart_rate", "9279-1": "resp_rate", "8480-6": "sbp",
    "8462-4": "dbp", "20564-1": "spo2", "8310-5": "temp_f",
    "8302-2": "height_in", "29463-7": "weight_lb", "39156-5": "bmi",
}


def get_con(mem_limit=MEM_LIMIT, threads=THREADS, tmp_dir=TMP_DIR):
    """Cap DuckDB's RAM use; anything over the limit spills to tmp_dir on disk."""
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{mem_limit}'")
    con.execute(f"SET threads={threads}")
    con.execute(f"PRAGMA temp_directory='{tmp_dir}'")
    return con


def register_source(con):
    con.execute(f"""
        CREATE OR REPLACE VIEW raw AS
        SELECT * FROM read_csv_auto('{CSV_PATH}', SAMPLE_SIZE=-1)
    """)


# ---------------------------------------------------------------------
# 1. Leakage-guarded, deduplicated event table (materialized once, reused
#    by everything downstream instead of rescanning the CSV each time)
# ---------------------------------------------------------------------

def build_events_clean(con):
    con.execute(f"""
        CREATE OR REPLACE TABLE events_clean AS
        SELECT DISTINCT *
        FROM raw
        WHERE patient_id IS NOT NULL
          AND date IS NOT NULL
          AND NOT (record_type = 'diagnosis' AND upper(code) LIKE '{OUD_LEAKAGE_PREFIX}%')
    """)
    n_total = con.execute("SELECT COUNT(*) FROM raw").fetchone()[0]
    n_clean = con.execute("SELECT COUNT(*) FROM events_clean").fetchone()[0]
    print(f"  {n_total:,} raw rows -> {n_clean:,} after leakage guard + dedup "
          f"({n_total - n_clean:,} removed)")


# ---------------------------------------------------------------------
# 2. Per-patient metadata: label, demographics, event count, bucket
# ---------------------------------------------------------------------

def build_patient_meta(con):
    con.execute(f"""
        CREATE OR REPLACE TABLE patient_meta AS
        SELECT
            patient_id,
            MAX(TRY_CAST(label AS DOUBLE)) AS label,
            COUNT(*) AS n_events,
            MAX(sex) AS sex,
            MAX(race) AS race,
            MAX(ethnicity) AS ethnicity,
            MAX(marital_status) AS marital_status,
            MAX(year_of_birth) AS year_of_birth,
            abs(hash(patient_id)) % {N_BUCKETS} AS patient_bucket
        FROM events_clean
        GROUP BY patient_id
    """)


# ---------------------------------------------------------------------
# 3. Tokenize every surviving event: token string, numeric value (only
#    meaningful for vital/lab rows), elapsed time since previous event
# ---------------------------------------------------------------------

def build_events_tok(con, min_events=MIN_EVENTS):
    con.execute(f"""
        CREATE OR REPLACE TABLE events_tok AS
        SELECT
            e.patient_id,
            e.date AS event_date,
            e.record_type || '|' || COALESCE(e.code, 'NA') AS token,
            CASE WHEN e.record_type IN ('vital', 'lab')
                 THEN TRY_CAST(e.value AS DOUBLE) ELSE NULL END AS num_value,
            CASE WHEN e.record_type IN ('vital', 'lab')
                      AND TRY_CAST(e.value AS DOUBLE) IS NOT NULL
                 THEN 0.0 ELSE 1.0 END AS value_missing,
            COALESCE(
                DATEDIFF('day',
                         LAG(e.date) OVER (PARTITION BY e.patient_id ORDER BY e.date),
                         e.date),
                0
            ) AS delta_days,
            ROW_NUMBER() OVER (PARTITION BY e.patient_id ORDER BY e.date) - 1 AS t_idx,
            pm.label,
            pm.patient_bucket
        FROM events_clean e
        JOIN patient_meta pm
          ON pm.patient_id = e.patient_id AND pm.n_events >= {min_events}
    """)


# ---------------------------------------------------------------------
# 4. Vocabulary + normalization stats - fit on TRAINING patients only
# ---------------------------------------------------------------------

def build_vocab(con, train_buckets, min_token_count=MIN_TOKEN_COUNT):
    bucket_list = ",".join(str(b) for b in train_buckets)
    df = con.execute(f"""
        SELECT token, COUNT(*) AS n
        FROM events_tok
        WHERE patient_bucket IN ({bucket_list})
        GROUP BY token
        HAVING COUNT(*) >= {min_token_count}
        ORDER BY n DESC, token
    """).fetchdf()
    # 0 = PAD, 1 = UNK (reserved); real tokens start at 2
    df["token_id"] = range(2, 2 + len(df))
    split = df["token"].str.split("|", n=1, expand=True)
    df["record_type"] = split[0]
    df["code"] = split[1]
    return df


def compute_value_delta_stats(con, train_buckets):
    bucket_list = ",".join(str(b) for b in train_buckets)
    value_mean, value_std = con.execute(f"""
        SELECT AVG(num_value), STDDEV_POP(num_value)
        FROM events_tok
        WHERE patient_bucket IN ({bucket_list}) AND num_value IS NOT NULL
    """).fetchone()
    delta_mean, delta_std = con.execute(f"""
        SELECT AVG(LN(1 + delta_days)), STDDEV_POP(LN(1 + delta_days))
        FROM events_tok
        WHERE patient_bucket IN ({bucket_list})
    """).fetchone()
    return {
        "value_mean": float(value_mean or 0.0),
        "value_std": float(value_std or 1.0) or 1.0,
        "delta_mean": float(delta_mean or 0.0),
        "delta_std": float(delta_std or 1.0) or 1.0,
    }


# ---------------------------------------------------------------------
# 5. Final tokenized event sequences, hash-bucketed by patient
# ---------------------------------------------------------------------

def build_final_sequences(con, vocab_df, stats):
    vocab_df[["token", "token_id"]].to_parquet("vocab_lookup.parquet", index=False)

    con.execute(f"""
        CREATE OR REPLACE TABLE sequences AS
        SELECT
            e.patient_id,
            e.event_date,
            e.t_idx,
            COALESCE(v.token_id, 1) AS token_id,
            (COALESCE(e.num_value, {stats['value_mean']}) - {stats['value_mean']})
                / {stats['value_std']} AS num_value_z,
            e.value_missing,
            (LN(1 + e.delta_days) - {stats['delta_mean']}) / {stats['delta_std']} AS log_delta_z,
            e.delta_days,
            e.label,
            e.patient_bucket
        FROM events_tok e
        LEFT JOIN read_parquet('vocab_lookup.parquet') v ON e.token = v.token
    """)
    con.execute("""
        COPY sequences TO 'sequences.parquet'
        (FORMAT PARQUET, PARTITION_BY (patient_bucket), OVERWRITE_OR_IGNORE 1)
    """)


# ---------------------------------------------------------------------
# 6. Code co-occurrence graph (GNN+LSTM / GNN+T-LSTM), capped to
#    N_GRAPH_NODES most common procedure/medication/diagnosis tokens so the
#    dense adjacency stays small regardless of total vocab size
# ---------------------------------------------------------------------

def build_code_graph(con, vocab_df, n_graph_nodes=N_GRAPH_NODES,
                      min_cooccurrence=5, max_edges=200000):
    graph_vocab = (
        vocab_df[vocab_df["record_type"].isin(GRAPH_RECORD_TYPES)]
        .sort_values("n", ascending=False)
        .head(n_graph_nodes)
        .reset_index(drop=True)
    )
    graph_vocab["graph_node_id"] = range(len(graph_vocab))

    con.execute("CREATE OR REPLACE TABLE graph_node_tbl(graph_node_id INTEGER, token VARCHAR)")
    if len(graph_vocab):
        values_sql = ",\n".join(
            f"({r.graph_node_id}, '{r.token}')" for r in graph_vocab.itertuples()
        )
        con.execute(f"INSERT INTO graph_node_tbl VALUES {values_sql}")

    con.execute("""
        CREATE OR REPLACE TABLE graph_hits AS
        SELECT e.patient_id, e.event_date, g.graph_node_id
        FROM events_tok e
        JOIN graph_node_tbl g ON e.token = g.token
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE graph_edges AS
        SELECT a.graph_node_id AS src, b.graph_node_id AS dst, COUNT(*) AS weight
        FROM graph_hits a
        JOIN graph_hits b
          ON a.patient_id = b.patient_id
         AND a.event_date = b.event_date
         AND a.graph_node_id < b.graph_node_id
        GROUP BY a.graph_node_id, b.graph_node_id
        HAVING COUNT(*) >= {min_cooccurrence}
        ORDER BY weight DESC
        LIMIT {max_edges}
    """)
    edges = con.execute("SELECT src, dst, weight FROM graph_edges").fetchall()
    nodes = [
        {"graph_node_id": int(r.graph_node_id), "token": r.token,
         "token_id": int(r.token_id), "record_type": r.record_type, "code": r.code}
        for r in graph_vocab.itertuples()
    ]
    return nodes, edges


# ---------------------------------------------------------------------
# 7. Legacy top-K pivot table, kept only for the tabular models
#    (LogReg/RF/XGBoost don't need the full-vocab token representation)
# ---------------------------------------------------------------------

def get_top_codes(con, record_type, k):
    q = f"""
        SELECT code, COUNT(*) AS n
        FROM events_clean
        WHERE record_type = '{record_type}'
        GROUP BY code
        ORDER BY n DESC
        LIMIT {k}
    """
    return [r[0] for r in con.execute(q).fetchall()]


def build_visits(con, top_proc, top_med, top_diag):
    proc_cols = ",\n".join(
        f"MAX(CASE WHEN record_type='procedure' AND code='{c}' THEN 1 ELSE 0 END) AS proc_{i}"
        for i, c in enumerate(top_proc)
    )
    med_cols = ",\n".join(
        f"MAX(CASE WHEN record_type='medication_ingredient' AND code='{c}' THEN 1 ELSE 0 END) AS med_{i}"
        for i, c in enumerate(top_med)
    )
    diag_cols = ",\n".join(
        f"MAX(CASE WHEN record_type='diagnosis' AND code='{c}' THEN 1 ELSE 0 END) AS diag_{i}"
        for i, c in enumerate(top_diag)
    )
    vital_cols = ",\n".join(
        f"AVG(CASE WHEN record_type='vital' AND code='{code}' THEN TRY_CAST(value AS DOUBLE) END) AS {name}"
        for code, name in VITAL_MAP.items()
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE visits AS
        SELECT
            patient_id,
            date AS visit_date,
            MAX(CASE WHEN record_type='encounter' AND code='AMB' THEN 1 ELSE 0 END) AS enc_ambulatory,
            MAX(CASE WHEN record_type='encounter' AND code='IMP' THEN 1 ELSE 0 END) AS enc_inpatient,
            COUNT(*) AS n_rows_visit,
            {vital_cols},
            {proc_cols},
            {med_cols},
            {diag_cols},
            MAX(TRY_CAST(label AS DOUBLE)) AS label,
            MAX(sex) AS sex,
            MAX(race) AS race,
            MAX(ethnicity) AS ethnicity,
            MAX(marital_status) AS marital_status,
            MAX(year_of_birth) AS year_of_birth
        FROM events_clean
        GROUP BY patient_id, date
    """)


def build_patient_level(con):
    cols = con.execute("DESCRIBE visits").fetchdf()["column_name"].tolist()
    exclude = {"patient_id", "visit_date", "label", "sex", "race",
               "ethnicity", "marital_status", "year_of_birth"}
    feature_cols = [c for c in cols if c not in exclude]
    agg = ",\n".join(f"AVG({c}) AS {c}_mean, MAX({c}) AS {c}_max" for c in feature_cols)
    con.execute(f"""
        CREATE OR REPLACE TABLE patient_level AS
        SELECT
            patient_id,
            COUNT(*) AS n_visits,
            MIN(visit_date) AS first_visit,
            MAX(visit_date) AS last_visit,
            {agg},
            MAX(TRY_CAST(label AS DOUBLE)) AS label,
            MAX(sex) AS sex,
            MAX(race) AS race,
            MAX(ethnicity) AS ethnicity,
            MAX(marital_status) AS marital_status,
            MAX(year_of_birth) AS year_of_birth
        FROM visits
        GROUP BY patient_id
    """)
    con.execute("COPY patient_level TO 'patient_level.parquet' (FORMAT PARQUET)")


def main():
    train_buckets, val_buckets, test_buckets = get_bucket_splits()
    print(f"Bucket split: {len(train_buckets)} train / {len(val_buckets)} val / "
          f"{len(test_buckets)} test (of {N_BUCKETS} total)")

    con = get_con()
    register_source(con)

    print("Materializing leakage-guarded, deduplicated event table ...")
    build_events_clean(con)

    print("Building per-patient metadata (label, demographics, event counts) ...")
    build_patient_meta(con)
    con.execute(f"COPY (SELECT * FROM patient_meta WHERE n_events >= {MIN_EVENTS}) "
                f"TO 'patient_static.parquet' (FORMAT PARQUET)")

    print("Tokenizing events (record_type|code + numeric/time features) ...")
    build_events_tok(con)

    print("Building vocabulary from TRAINING patients only ...")
    vocab_df = build_vocab(con, train_buckets)
    vocab_json = {
        "pad_id": 0, "unk_id": 1,
        "token_to_id": dict(zip(vocab_df["token"], vocab_df["token_id"].astype(int))),
    }
    json.dump(vocab_json, open("vocab.json", "w"))
    print(f"  vocab size (incl. PAD/UNK): {len(vocab_df) + 2}")

    print("Computing normalization stats from TRAINING patients only ...")
    stats = compute_value_delta_stats(con, train_buckets)
    json.dump(stats, open("preprocess_stats.json", "w"))

    print("Writing tokenized sequences.parquet ...")
    build_final_sequences(con, vocab_df, stats)

    print("Building code co-occurrence graph (for GNN+LSTM / GNN+T-LSTM) ...")
    nodes, edges = build_code_graph(con, vocab_df)
    json.dump({
        "nodes": nodes,
        "edges": [{"src": s, "dst": d, "weight": w} for s, d, w in edges],
    }, open("code_graph.json", "w"))
    print(f"  graph: {len(nodes)} nodes, {len(edges)} edges")

    print("Building legacy top-K pivot table (tabular models only) ...")
    top_proc = get_top_codes(con, "procedure", TOP_K_PROC)
    top_med = get_top_codes(con, "medication_ingredient", TOP_K_MED)
    top_diag = get_top_codes(con, "diagnosis", TOP_K_DIAG)
    json.dump({"proc": top_proc, "med": top_med, "diag": top_diag}, open("code_vocab.json", "w"))
    build_visits(con, top_proc, top_med, top_diag)
    build_patient_level(con)

    print("Done: vocab.json, preprocess_stats.json, patient_static.parquet, "
          "sequences.parquet/, code_graph.json, patient_level.parquet")


if __name__ == "__main__":
    main()
