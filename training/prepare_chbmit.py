"""Download and preprocess the CHB-MIT Scalp EEG database for P1.

Usage
-----
    # 1. download a few patients first (each is 1-3 GB)
    python prepare_chbmit.py --download --patients chb01 chb02 chb03

    # 2. filter, window and save one .npz per recording
    python prepare_chbmit.py --preprocess --patients chb01 chb02 chb03

Each recording is saved as its own file so train/test splits are always made
at recording or patient level, never at window level (see splits.py and
EVALUATION_PROTOCOL.md).
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://physionet.org/files/chbmit/1.0.0"
# PhysioNet's official AWS Open Data mirror: same files, much faster. Integrity is
# still checked against PhysioNet's own SHA256SUMS.txt (--verify).
MIRROR_URL = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "chbmit"
OUT_DIR = ROOT / "data" / "processed"

FS = 256  # CHB-MIT sampling rate (Hz)

# 18 bipolar channels present in (almost) every CHB-MIT recording.
CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]

# chb21 was recorded from the same subject as chb01, 1.5 years later.
SUBJECT_OF = {"chb21": "chb01"}


def subject_id(patient):
    return SUBJECT_OF.get(patient, patient)


# ---------------------------------------------------------------- download

def _fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    # quote() keeps '/' but encodes '+' (e.g. chb02_16+.edf), which S3 would read as a space
    base, path = url.split("/1.0.0/", 1)
    url = f"{base}/1.0.0/{urllib.parse.quote(path)}"
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def download(patients, base_url):
    records = urllib.request.urlopen(f"{base_url}/RECORDS").read().decode().split()
    for p in patients:
        print(f"[{p}]")
        _fetch(f"{base_url}/{p}/{p}-summary.txt", RAW_DIR / p / f"{p}-summary.txt")
        for rec in records:
            if rec.startswith(p + "/"):
                _fetch(f"{base_url}/{rec}", RAW_DIR / rec)


def verify(patients):
    """Check downloaded files against PhysioNet's published SHA-256 checksums."""
    sums = urllib.request.urlopen(f"{BASE_URL}/SHA256SUMS.txt").read().decode().splitlines()
    expected = {}
    for line in sums:
        digest, name = line.split(maxsplit=1)
        expected[name.strip()] = digest
    bad = missing = 0
    for p in patients:
        # every .edf and the summary must be present (the .seizures files are not used)
        needed = [n for n in expected if n.startswith(p + "/") and n.endswith((".edf", "-summary.txt"))]
        ok = 0
        for rel in sorted(needed):
            f = RAW_DIR / rel
            if not f.exists():
                missing += 1
                print(f"  MISSING  {rel}")
                continue
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() == expected[rel]:
                ok += 1
            else:
                bad += 1
                print(f"  MISMATCH {rel}")
        print(f"[{p}] {ok}/{len(needed)} required files present and match PhysioNet SHA-256")
    if bad or missing:
        sys.exit(f"verification failed: {bad} mismatched, {missing} missing; re-run --download")


# ---------------------------------------------------------------- annotations

_FILE_RE = re.compile(r"File Name:\s*(\S+\.edf)")
_START_RE = re.compile(r"Seizure\s*\d*\s*Start Time:\s*(\d+)\s*seconds")
_END_RE = re.compile(r"Seizure\s*\d*\s*End Time:\s*(\d+)\s*seconds")


def parse_summary(text):
    """Return {edf_name: [(start_s, end_s), ...]} for every file in a summary."""
    seizures = {}
    current = None
    starts = []
    for line in text.splitlines():
        m = _FILE_RE.search(line)
        if m:
            current = m.group(1)
            seizures[current] = []
            starts = []
            continue
        if current is None:
            continue
        m = _START_RE.search(line)
        if m:
            starts.append(int(m.group(1)))
            continue
        m = _END_RE.search(line)
        if m:
            seizures[current].append((starts.pop(0), int(m.group(1))))
    return seizures


# ---------------------------------------------------------------- preprocess

def _pick_channels(raw):
    """Map the canonical channel list onto this file's names (MNE suffixes duplicates with -0, -1)."""
    names = {n.upper(): n for n in raw.ch_names}
    picked = []
    for ch in CHANNELS:
        for cand in (ch, ch + "-0"):
            if cand in names:
                picked.append(names[cand])
                break
        else:
            return None
    return picked


def preprocess_recording(edf_path, seizures, window_s, l_freq, h_freq):
    import mne

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="error")
    if int(raw.info["sfreq"]) != FS:
        raise ValueError(f"{edf_path.name}: unexpected fs {raw.info['sfreq']}")
    picks = _pick_channels(raw)
    if picks is None:
        return None
    raw.pick(picks)
    raw.filter(l_freq, h_freq, verbose="error")
    data = raw.get_data(units="uV").astype(np.float32)  # (ch, samples)

    win = int(window_s * FS)
    n_win = data.shape[1] // win
    x = data[:, : n_win * win].reshape(len(CHANNELS), n_win, win).transpose(1, 0, 2)

    # fraction of each window inside an annotated seizure
    mask = np.zeros(n_win * win, dtype=bool)
    for start, end in seizures:
        mask[start * FS : end * FS] = True
    frac = mask.reshape(n_win, win).mean(axis=1)

    return {
        "x": x.astype(np.float16),
        "y": (frac > 0.5).astype(np.int8),
        "seizure_frac": frac.astype(np.float32),
        "t_start": (np.arange(n_win) * window_s).astype(np.float32),
    }


def preprocess(patients, window_s, l_freq, h_freq):
    index_path = OUT_DIR / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}

    for p in patients:
        summary = RAW_DIR / p / f"{p}-summary.txt"
        if not summary.exists():
            sys.exit(f"{summary} missing; run with --download first")
        annotations = parse_summary(summary.read_text(errors="ignore"))

        for edf in sorted((RAW_DIR / p).glob("*.edf")):
            out = OUT_DIR / p / (edf.stem + ".npz")
            seizures = annotations.get(edf.name, [])
            if not out.exists():
                rec = preprocess_recording(edf, seizures, window_s, l_freq, h_freq)
                if rec is None:
                    print(f"  skip {edf.name}: montage lacks the standard channels")
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out, **rec)
                print(f"  {edf.name}: {len(rec['y'])} windows, {int(rec['y'].sum())} seizure")
            index[edf.stem] = {
                "patient": p,
                "subject": subject_id(p),
                "file": str(out.relative_to(OUT_DIR)),
                "n_seizures": len(seizures),
                "seizures_s": seizures,
            }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"window_s": window_s, "fs": FS, "band_hz": [l_freq, h_freq], "channels": CHANNELS}
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    index_path.write_text(json.dumps(index, indent=2))
    print(f"index: {len(index)} recordings -> {index_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patients", nargs="+", required=True, help="e.g. chb01 chb02 (or 'all')")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--source", choices=["mirror", "physionet"], default="mirror",
                    help="download from the AWS mirror (fast) or physionet.org")
    ap.add_argument("--verify", action="store_true", help="check files against PhysioNet SHA-256 sums")
    ap.add_argument("--preprocess", action="store_true")
    ap.add_argument("--window", type=float, default=4.0, help="window length in seconds")
    ap.add_argument("--band", type=float, nargs=2, default=[0.5, 40.0], help="band-pass edges in Hz")
    args = ap.parse_args()

    patients = args.patients
    if patients == ["all"]:
        patients = [f"chb{i:02d}" for i in range(1, 25)]

    if args.download:
        download(patients, MIRROR_URL if args.source == "mirror" else BASE_URL)
    if args.verify:
        verify(patients)
    if args.preprocess:
        preprocess(patients, args.window, *args.band)
    if not (args.download or args.verify or args.preprocess):
        ap.error("choose --download, --verify and/or --preprocess")


if __name__ == "__main__":
    main()
