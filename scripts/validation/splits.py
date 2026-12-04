"""Label-blind deterministic group partitions and leakage assertions."""
import hashlib
import itertools

import pandas as pd


PARTITIONS = ("train", "validation", "test")
KEY = ["participant_id", "day", "start_marker", "end_marker", "video"]


def group_assignment(values, seed=11, namespace="participant"):
    """Stable hash thresholds: 60/20/20 in expectation, no label/row-order access."""
    result = {}
    for value in sorted(set(values.dropna().astype(str))):
        digest = hashlib.sha256(f"{seed}:{namespace}:{value}".encode()).digest()
        fraction = int.from_bytes(digest[:8], "big") / 2**64
        result[value] = PARTITIONS[0 if fraction < .6 else 1 if fraction < .8 else 2]
    return result


def generate(frame, scheme, seed=11):
    if scheme not in ("participant", "video", "joint"):
        raise ValueError("Unknown split scheme")
    result = frame[KEY].copy()
    result["row_id"] = frame.index
    complete = frame[KEY].notna().all(axis=1)
    duplicate = frame.duplicated(KEY, keep=False) & complete
    result["reason"] = "retained"
    result.loc[~complete, "reason"] = "incomplete_trial_key"
    result.loc[duplicate, "reason"] = "duplicate_trial_key"
    p = frame.participant_id.astype("string").map(group_assignment(frame.participant_id, seed, "participant"))
    v = frame.video.astype("string").map(group_assignment(frame.video, seed, "video"))
    result["split"] = p if scheme != "video" else v
    if scheme == "joint":
        result.loc[complete & ~duplicate & p.ne(v), "reason"] = "cross_partition_edge"
    result.loc[result.reason.ne("retained"), "split"] = "excluded"
    validate(frame, result, scheme)
    return result


def validate(frame, assignment, scheme):
    if len(assignment) != len(frame) or not assignment.row_id.is_unique:
        raise AssertionError("Each input row needs exactly one assignment")
    if set(assignment.row_id) != set(frame.index):
        raise AssertionError("Assignments do not cover the original row IDs")
    if not assignment.split.isin([*PARTITIONS, "excluded"]).all():
        raise AssertionError("Unknown partition")
    retained = assignment[assignment.split.ne("excluded")]
    if retained[KEY].isna().any().any() or retained.duplicated(KEY).any():
        raise AssertionError("Retained trial identities must be complete and unique")
    fields = ["participant_id"] if scheme == "participant" else ["video"]
    if scheme == "joint":
        fields = ["participant_id", "video"]
    overlaps = {}
    for field in fields:
        for a, b in itertools.combinations(PARTITIONS, 2):
            overlap = set(retained.loc[retained.split.eq(a), field]) & set(retained.loc[retained.split.eq(b), field])
            overlaps[f"{field}:{a}:{b}"] = len(overlap)
    if any(overlaps.values()):
        raise AssertionError("Prohibited group overlap")
    return overlaps


def audit(frame, assignment, scheme, seed=11):
    """Targets enter only here, after assignments have been frozen."""
    aligned = frame.copy()
    aligned["split"] = assignment.set_index("row_id").split.reindex(frame.index)
    rows = {}
    for name in (*PARTITIONS, "excluded"):
        group = aligned[aligned.split.eq(name)]
        rows[name] = {
            "raw_rows": len(group), "participant_ids": int(group.participant_id.nunique()),
            "videos": int(group.video.nunique()),
            "subjective_n": int(group.self_reported_emotion_1.notna().sum()),
            "final_n": int(group.final_emotion_label.notna().sum()),
            "valence_arousal_n": int(group[["rating_valence", "rating_arousal"]].notna().all(axis=1).sum()),
            "subjective_classes": group.self_reported_emotion_1.value_counts().to_dict(),
        }
    return {"seed": seed, "partition_rule": "SHA256 thresholds 60/20/20; groups from all raw rows",
            "partitions": rows, "exclusion_reasons": assignment.reason.value_counts().to_dict(),
            "prohibited_overlap": validate(frame, assignment, scheme),
            "video_overlap_train_test": len(set(aligned.loc[aligned.split.eq('train'), 'video']) & set(aligned.loc[aligned.split.eq('test'), 'video'])),
            "participant_overlap_train_test": len(set(aligned.loc[aligned.split.eq('train'), 'participant_id']) & set(aligned.loc[aligned.split.eq('test'), 'participant_id']))}
