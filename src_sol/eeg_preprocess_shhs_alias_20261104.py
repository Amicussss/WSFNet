#!/usr/bin/env python3
"""C3-A2 NPZs for the SHHS1 recordings whose C3-A2 channel is not spelled ``EEG(sec)``.

``data/preprocess.py --dataset shhs_full`` selects the channel ``EEG(sec)`` and skips the 173
SHHS1 recordings that store the same C3-A2 derivation as ``EEG 2``, ``EEG2``, ``EEG sec`` or
``EEG(SEC)``.  The official 5,463-recording split contains some of them, so the split builder
reads C3 NPZs from ``data/EEG_shhs`` and from the directory written here.

This is the public counterpart of the alias-173 product of ``eeg_preprocess_shhs_extra.py``:
the same per-record channel choice, but taken from each EDF header instead of a header-audit
table, and the same frozen signal pipeline and NPZ layout (``eeg_preprocess.process_recording_shhs``).
A recording that has ``EEG(sec)`` is left to ``preprocess.py``; one that has none of the five
names is reported, not guessed.

    python src_sol/eeg_preprocess_shhs_alias_20261104.py \
        --input-path ../data/polysomnography --output-path data/EEG_shhs_alias173 --workers 8
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path

import mne
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_preprocess as ep  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRIMARY = "EEG(sec)"
ALIASES = ("EEG 2", "EEG2", "EEG sec", "EEG(SEC)")  # spellings of C3-A2 found in SHHS1 headers


def c3_channel(edf: Path) -> tuple[str, str | None]:
    names = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR").ch_names
    if PRIMARY in names:
        return edf.stem, PRIMARY
    found = [name for name in ALIASES if name in names]
    if len(found) > 1:
        raise ValueError(f"{edf.name}: several C3-A2 aliases {found}")
    return edf.stem, (found[0] if found else None)


def worker(job):
    record_id, edf, label, output, channel, params = job
    row, reason = ep.process_recording_shhs(record_id, Path(edf), Path(label), Path(output),
                                            {**params, "channel": channel})
    return record_id, channel, row, reason


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-path", type=Path, default=PROJECT_ROOT.parent / "data/polysomnography")
    parser.add_argument("--output-path", type=Path, default=PROJECT_ROOT / "data/EEG_shhs_alias173")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--records", nargs="*", default=None, help="restrict to these record ids")
    args = parser.parse_args()

    raw = yaml.safe_load((PROJECT_ROOT / "configs/eeg_preprocess.yaml").read_text())
    params = {k: raw[k] for k in ("target_fs", "bandpass_low", "bandpass_high", "filter_order")}
    edf_dir = args.input_path / "edfs" / "shhs1"
    label_dir = args.input_path / "annotations-events-profusion" / "shhs1"
    edfs = sorted(edf_dir.glob("*.edf"))
    if args.records:
        edfs = [e for e in edfs if e.stem in set(args.records)]
    if not edfs:
        raise FileNotFoundError(f"no SHHS1 EDFs under {edf_dir}")
    with mp.Pool(args.workers) as pool:
        channels = dict(pool.map(c3_channel, edfs))
    missing = sorted(r for r, c in channels.items() if c is None)
    if missing:
        raise LookupError(f"{len(missing)} recordings have no C3-A2 channel under any known name: {missing[:10]}")
    jobs = []
    for edf in edfs:
        channel = channels[edf.stem]
        if channel == PRIMARY:
            continue
        labels = sorted(label_dir.glob(f"{edf.stem}*"))
        if not labels:
            raise FileNotFoundError(f"{edf.stem}: no Profusion annotation under {label_dir}")
        jobs.append((edf.stem, str(edf), str(labels[0]), str(args.output_path), channel, params))
    if args.output_path.exists() and any(args.output_path.iterdir()):
        raise FileExistsError(f"refusing to write into a non-empty directory: {args.output_path}")
    args.output_path.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    with mp.Pool(args.workers) as pool:
        for record_id, channel, row, reason in pool.imap_unordered(worker, jobs):
            print(f"{record_id} {channel}: {'ok' if reason is None else 'skipped: ' + reason}", flush=True)
            (rows.append(row) if reason is None else skipped.append({"record_id": record_id, "reason": reason}))
    rows.sort(key=lambda r: r["record_id"])
    if rows:
        with open(args.output_path / "index.csv", "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output_path / "preprocess_metadata.json").write_text(json.dumps({
        "created_at": datetime.now().astimezone().isoformat(), "command": [sys.executable, *sys.argv],
        "config": {**params, "input_path": str(args.input_path), "channel_rule": "C3-A2 alias from EDF header"},
        "channel_per_record": {j[0]: j[4] for j in sorted(jobs)},
        "completed": len(rows), "skipped": skipped, "mne": mne.__version__,
    }, indent=2))
    print(f"{len(rows)} written, {len(skipped)} skipped -> {args.output_path}")


if __name__ == "__main__":
    main()
