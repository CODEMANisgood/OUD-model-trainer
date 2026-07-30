"""
Single source of truth for the deterministic train/val/test patient-bucket
split. feature_engineering.py needs this to fit the vocabulary and
normalization stats on TRAINING patients only (no val/test leakage into
preprocessing); train_models.py needs the identical split at training time.
Both import from here so they can never drift apart.

Patients are assigned to one of N_BUCKETS via a hash of patient_id (computed
in DuckDB as abs(hash(patient_id)) % N_BUCKETS) - this module only defines
which bucket *indices* belong to which split.
"""

N_BUCKETS = 64


def get_bucket_splits(n_buckets=N_BUCKETS):
    all_buckets = list(range(n_buckets))
    n_test = max(1, int(n_buckets * 0.15))
    test_buckets = all_buckets[-n_test:]
    remaining = all_buckets[:-n_test]
    n_val = max(1, int(len(remaining) * 0.15))
    val_buckets = remaining[-n_val:]
    train_buckets = remaining[:-n_val]
    return train_buckets, val_buckets, test_buckets
