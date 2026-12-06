"""Read local annotation CSVs only; exit 2 if Phase 2 inputs are unavailable.

No network calls, BDF reads, model fits, or participant-level output. This is
an availability/schema gate, not a substitute for the population EDA.
"""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
from zoneinfo import ZoneInfo

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REQUIRED = {
    "labels_train.csv": {
        "cohort", "participant_id", "day", "video", "start_marker", "end_marker",
        "rating_valence", "rating_arousal", "rating_dominance",
        "self_reported_emotion_1", "self_reported_emotion_2", "self_reported_emotion_3",
        "default_emotion_label", "expected_emotion_label", "expected_emotion_source",
        "final_emotion_label", "video_theme", "video_presentation_order", "flagged_outliers",
    },
    "participants_train.csv": {"cohort", "participant_id", "age", "gender"},
    "markers.csv": {"Emotion or task", "Start Marker", "End Marker", "Repetition"},
    # Inspect actual catalog vocabulary before designing a validated join.
    "videos/videos.csv": set(),
}


def inspect_inputs(data):
    """Retain sentinel row counts; never emit identifiers, labels, or raw rows."""
    results = {}
    for relative, required_columns in REQUIRED.items():
        path = data / relative
        if not path.is_file():
            results[relative] = {"status": "MISSING", "required_path": str(path)}
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        item = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}
        try:
            raw = pd.read_csv(path, dtype="string", keep_default_na=False)
            clean = pd.read_csv(path, na_values=["TESTSUBJECT"], low_memory=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError, ValueError):
            # Parser exceptions can contain raw restricted row contents.
            item.update(status="INVALID_CSV", reason="CSV could not be parsed; inspect locally")
            results[relative] = item
            continue
        absent = sorted(required_columns - set(clean.columns))
        item.update(
            status="SCHEMA_MISMATCH" if absent else ("EMPTY_TABLE" if clean.empty else "AVAILABLE"),
            raw_rows=len(raw), columns=list(clean.columns),
            missing_required_columns=absent,
            inferred_dtypes={str(c): str(t) for c, t in clean.dtypes.items()},
            sentinel_rows=int(raw.eq("TESTSUBJECT").any(axis=1).sum()),
            sentinel_by_field={str(c): int(n) for c, n in raw.eq("TESTSUBJECT").sum().items()},
            missing_by_field={str(c): int(n) for c, n in clean.isna().sum().items()},
        )
        if "participant_id" in clean:
            item["available_participant_ids"] = int(clean.participant_id.nunique())
        results[relative] = item
    return results


def git_revision():
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/eda")
    parser.add_argument("--dataset-revision", default=None,
                        help="Verified dataset commit, if known; never substitute code HEAD")
    args = parser.parse_args(argv)
    tables = inspect_inputs(args.data)
    ready = all(t["status"] == "AVAILABLE" for t in tables.values())
    now = datetime.now(ZoneInfo("Europe/Paris")).isoformat(timespec="seconds")
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = {
        "generated_at": now, "timezone": "Europe/Paris", "code_revision": git_revision(),
        "preflight_source_sha256": script_hash,
        "dataset_revision": args.dataset_revision,
        "dataset_revision_status": "caller_supplied" if args.dataset_revision else "UNKNOWN",
        "python": platform.python_version(),
        "versions": {p: importlib.metadata.version(p) for p in ("pandas", "numpy")},
        "status": "INPUTS_AVAILABLE" if ready else "BLOCKED",
        "tables": tables,
        "assumptions": ["TESTSUBJECT is missing; retain raw-row coverage",
                        "No BDF scans, downloads, training or external transfer",
                        "Input availability does not establish valid joins or evaluation feasibility"],
        "sharing": "Internal local provenance; review before public sharing",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "phase2_preflight.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["# Phase 2: annotation EDA readiness", "", f"Audit: {now}.", "",
             f"Status: **{manifest['status']}**. No population EDA or signal analysis was run.", "",
             "| Required local input | Status |", "|---|---|"]
    for name, item in tables.items():
        lines.append(f"| `{name}` | {item['status']} |")
    lines += ["", "## Observed findings", "",
              "Participant/trial counts, label and rating coverage, join integrity and split "
              "feasibility are not established by this preflight. Missing tables are not zero trials.",
              "", "No participant subset, download-size estimate or evidence-based hypothesis "
              "ranking can be selected until the annotation EDA is complete.", "",
              "Dataset revision: " + (args.dataset_revision or "unknown; must be verified") + ".",
              "", "See `phase2_preflight.json` for schema, software and input provenance; "
              "`data_quality.md` and `../research/progress.md` record blockers and next steps.", "",
              "The earlier sample-only report is retained as `phase1_sample_summary.md`. "
              "Its measurements were not rerun and are not full-dataset findings.", ""]
    (args.out / "summary.md").write_text("\n".join(lines))
    unavailable = [name for name, item in tables.items() if item["status"] != "AVAILABLE"]
    print(manifest["status"] + (": " + ", ".join(unavailable) if unavailable else ""))
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
