"""Leakage-safe train/test splits for CHB-MIT (see EVALUATION_PROTOCOL.md).

Splits are made over *recordings* listed in data/processed/index.json, never
over individual windows.
"""

import json
from pathlib import Path

INDEX = Path(__file__).resolve().parents[1] / "data" / "processed" / "index.json"


def load_index(path=INDEX):
    return json.loads(Path(path).read_text())


def leave_one_patient_out(index):
    """Cross-patient folds. chb01 and chb21 (same subject) always share a fold."""
    subjects = sorted({r["subject"] for r in index.values()})
    for test_subject in subjects:
        test = [k for k, r in index.items() if r["subject"] == test_subject]
        train = [k for k, r in index.items() if r["subject"] != test_subject]
        yield test_subject, train, test


def leave_one_seizure_recording_out(index, patient):
    """Patient-specific folds: each recording that contains a seizure is held out once.

    Seizure-free recordings of the same patient stay in training, except one
    seizure-free recording per fold (round robin) held out to measure false
    alarms per hour on unseen data.
    """
    recs = sorted(k for k, r in index.items() if r["patient"] == patient)
    seizure_recs = [k for k in recs if index[k]["n_seizures"] > 0]
    clean_recs = [k for k in recs if index[k]["n_seizures"] == 0]
    for i, held in enumerate(seizure_recs):
        test = [held]
        if clean_recs:
            test.append(clean_recs[i % len(clean_recs)])
        train = [k for k in recs if k not in test]
        yield held, train, test


def assert_disjoint(train, test):
    overlap = set(train) & set(test)
    if overlap:
        raise AssertionError(f"leakage: recordings in both train and test: {sorted(overlap)}")
