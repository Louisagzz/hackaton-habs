"""Pinned-release, annotation/metadata-only population EDA. Never opens BDFs.

All detailed outputs are restricted local research artifacts under reports/.
Reuses Phase 1 table summaries while adding metadata joins and split audits.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/validation"))
from splits import KEY, audit, generate
from run import table_audit

REVISION = "3fea05994e17494a4da6b1d50ad7b7e8d4cdb096"
EMOTIONS = ["anger", "fear", "disgust", "sadness", "joy", "surprise", "excitement", "relaxation", "guilt", "sensuality", "curiosity", "neutral"]
SOURCES = ["default_emotion_label", "expected_emotion_label", "self_reported_emotion_1", "final_emotion_label"]
RATINGS = ["rating_valence", "rating_arousal", "rating_dominance"]


def save(frame, folder, name):
    frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.9g")


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(path, data):
    path.write_text(json.dumps(clean_json(data), indent=2, allow_nan=False) + "\n")


def disagreement(frame, a, b):
    pair = frame[[a, b]].dropna()
    return {"paired_n": len(pair), "disagree_n": int(pair[a].ne(pair[b]).sum()),
            "disagree_fraction": float(pair[a].ne(pair[b]).mean()) if len(pair) else None}


def variance_decomposition(frame, rating, group):
    d = frame[[rating, group]].dropna()
    means = d.groupby(group)[rating].transform("mean")
    ss_within = float(((d[rating] - means)**2).sum())
    ss_total = float(((d[rating] - d[rating].mean())**2).sum())
    return {"n": len(d), "groups": int(d[group].nunique()), "within_ss_fraction": ss_within/ss_total if ss_total else None,
            "between_ss_fraction": 1-ss_within/ss_total if ss_total else None,
            "interpretation": "Row-weighted descriptive sums of squares, not ICC or causal variance"}


def event_coverage(onset, duration, segment):
    """Canonical onset conversion; duration is valid span, not BDF padding."""
    if segment is None:
        return np.nan, 0., "missing_segment"
    if onset is None or duration is None or not np.isfinite(onset) or not np.isfinite(duration) or duration <= 0:
        return np.nan, 0., "invalid_event_timing"
    relative = onset - segment["metadata_time_origin_s"]
    end = relative + duration
    covered = max(0., min(end, segment["duration_s"]) - max(relative, 0.))
    status = "full" if relative >= -1e-6 and end <= segment["duration_s"] + 1e-6 else "partial" if covered > 0 else "outside"
    return relative, covered, status


def clustered_disagreement_interval(frame, a, b, seed=11, replicates=1000):
    d = frame.dropna(subset=[a,b,'participant_id']).copy()
    d['difference'] = d[a].ne(d[b])
    groups = d.groupby('participant_id').difference.agg(['sum','count']).to_numpy()
    if not len(groups):
        return {'bootstrap_95_percentile_interval':None,'replicates':0,'clusters':0}
    rng = np.random.default_rng(seed)
    draw = rng.integers(0,len(groups),size=(replicates,len(groups)))
    sums = groups[draw].sum(axis=1)
    rates = sums[:,0]/sums[:,1]
    return {'bootstrap_95_percentile_interval':np.quantile(rates,[.025,.975]).tolist(),
            'replicates':replicates,'seed':seed,'cluster':'participant ID, not verified person', 'clusters':len(groups)}


def metadata_inventory(data, out, labels, people, remote):
    sessions, segments, events = [], [], []
    all_event_types = Counter()
    all_event_timing_sources = Counter()
    meta_paths = sorted((data / "PREPROCESSED").rglob("*_metadata.json"))
    cohort_lookup = people.dropna(subset=["participant_id"]).set_index("participant_id").cohort.to_dict()
    for path in meta_paths:
        document = json.loads(path.read_text())
        all_event_types.update(event.get('trial_type','missing') for event in document['events'])
        all_event_timing_sources.update((event.get('onset_source'),event.get('duration_source')) for event in document['events'])
        export = document["dataset_export"]
        if export["source"] != "PREPROCESSED":
            raise ValueError("Unexpected metadata source")
        pid = export["participant_id"]
        day = int(re.search(r"\d+", str(export["day"]))[0])
        base = {"participant_id": pid, "day": day, "cohort": cohort_lookup.get(pid), "protocol": export.get("protocol")}
        taskmap = export["segments"]
        sessions.append({**base, "metadata_path": str(path.relative_to(data)),
                         **{f"has_{task}": task in taskmap for task in ["resting-state", "emotion-video", "artefact"]}})
        for task, segment in taskmap.items():
            root = path.parent.relative_to(data)
            bdf = str(root / segment["file"])
            record_map = str(root / segment["record_map"])
            segments.append({**base, "task": task, "duration_s": segment["duration_s"],
                             "n_samples": segment["n_samples"], "metadata_origin_s": segment["metadata_time_origin_s"],
                             "source_origin_s": segment.get("source_time_origin_s"),
                             "alignment_residual_s": segment.get("alignment_max_residual_s"),
                             "bdf_path": bdf, "map_path": record_map,
                             "remote_bdf_bytes": remote.get(bdf), "remote_map_bytes": remote.get(record_map),
                             "event_indices_n": len(segment.get("event_indices", [])),
                             "partial_event_indices_n": len(segment.get("partial_event_indices", []))})
        for idx, event in enumerate(document["events"]):
            if not event.get("media_file"):
                continue
            onset, duration = event.get("onset_s"), event.get("duration_s")
            segment = taskmap.get("emotion-video")
            relative, covered, status = event_coverage(onset,duration,segment)
            events.append({**base, "event_index": idx, "start_marker": event.get("marker_id"),
                           "event_video": Path(event["media_file"]).name, "onset_s": onset,
                           "duration_s": duration, "relative_onset_s": relative, "covered_s": covered,
                           "timing_status": status, "metadata_emotion": event.get("emotion_label"),
                           "rating_tool": event.get("rating_tool"), "metadata_valence": event.get("valence_score"),
                           "metadata_arousal": event.get("arousal_score"),
                           "onset_source": event.get("onset_source"), "duration_source": event.get("duration_source")})
    sessions, segments, events = map(pd.DataFrame, (sessions, segments, events))
    if sessions.duplicated(["participant_id", "day"]).any():
        raise ValueError("Duplicate PREPROCESSED sessions; cannot safely combine")
    save(sessions, out, "metadata_sessions_internal")
    save(segments, out, "metadata_segments_internal")
    save(events, out, "metadata_events_internal")
    key = ["participant_id", "day", "start_marker"]
    event_counts = events.groupby(key, dropna=False).size().rename("event_matches").reset_index()
    unique_events = events.merge(event_counts, on=key, validate="many_to_one")
    unique_events = unique_events[unique_events.event_matches.eq(1)]
    joined = labels.reset_index(names="row_id").merge(event_counts, on=key, how="left", validate="many_to_one")
    joined = joined.merge(unique_events[key + ["event_video", "timing_status", "rating_tool", "metadata_emotion"]], on=key, how="left", validate="many_to_one")
    joined["join_reason"] = "matched_full"
    joined.loc[joined.timing_status.notna() & joined.timing_status.ne("full"), "join_reason"] = "matched_not_full"
    joined.loc[joined.event_video.notna() & joined.video.ne(joined.event_video), "join_reason"] = "video_mismatch"
    joined.loc[joined.event_matches.isna(), "join_reason"] = "no_event_match"
    joined.loc[joined.event_matches.gt(1), "join_reason"] = "ambiguous_event"
    joined.loc[joined[key].isna().any(axis=1), "join_reason"] = "incomplete_annotation_key"
    session_keys = set(map(tuple,sessions[['participant_id','day']].to_numpy()))
    joined['metadata_session_present'] = [(p,d) in session_keys for p,d in joined[['participant_id','day']].itertuples(index=False,name=None)]
    save(joined, out, "annotation_event_joins_internal")
    save(events.groupby(["cohort", "timing_status"], dropna=False).size().rename("events").reset_index(), out, "metadata_timing_by_cohort")
    save(segments.groupby(["cohort", "task"], dropna=False).agg(segments=("day", "size"), participants=("participant_id", "nunique"), duration_s=("duration_s", "sum"), median_duration_s=("duration_s", "median")).reset_index(), out, "segment_coverage_by_cohort")
    save(sessions.groupby(["cohort", "protocol"], dropna=False).size().rename("sessions").reset_index(), out, "protocols_by_cohort")
    save(joined.groupby(["cohort", "join_reason"], dropna=False).size().rename("rows").reset_index(), out, "joins_by_cohort")
    anomalies = events[events.timing_status.ne("full")]
    save(anomalies, out, "metadata_anomalies_internal")
    event_inventory={'all_event_count':sum(all_event_types.values()),'all_event_trial_types':dict(all_event_types),
                     'all_event_timing_sources':{str(k):v for k,v in all_event_timing_sources.items()}}
    return sessions, segments, events, joined, meta_paths, event_inventory


def pilot_manifests(labels, joined, sessions, segments, remote_info, out):
    remote = {f["path"]: f["size"] for f in remote_info["files"]}
    verified = joined[joined.join_reason.eq("matched_full")].copy()
    verified["subjective"] = verified.self_reported_emotion_1.notna()
    verified["ratings"] = verified[["rating_valence", "rating_arousal"]].notna().all(axis=1)
    verified["disagreement"] = verified.self_reported_emotion_1.notna() & verified.expected_emotion_label.notna() & verified.self_reported_emotion_1.ne(verified.expected_emotion_label)
    coverage = verified.groupby(["participant_id", "day", "cohort"]).agg(
        matched_trials=("row_id", "size"), subjective_trials=("subjective", "sum"),
        rating_trials=("ratings", "sum"), disagreement_trials=("disagreement", "sum")).reset_index()
    coverage = coverage.merge(sessions, on=["participant_id", "day", "cohort"], validate="one_to_one")
    coverage = coverage[coverage["has_resting-state"] & coverage["has_emotion-video"] & coverage.rating_trials.gt(0)]
    coverage = coverage.sort_values(["subjective_trials", "disagreement_trials", "rating_trials", "participant_id", "day"], ascending=[False, False, False, True, True]).drop_duplicates("participant_id")
    save(coverage, out, "pilot_candidates_internal")
    queues = {c: g.to_dict("records") for c, g in coverage.groupby("cohort", sort=True)}
    ordered = []
    while any(queues.values()):
        for c in sorted(queues):
            if queues[c]:
                ordered.append(queues[c].pop(0))
    summaries = {}
    for size in (10, 25, 50):
        selected = ordered[:size]
        file_paths = set()
        for item in selected:
            file_paths.add(item["metadata_path"])
            for row in segments[(segments.participant_id.eq(item["participant_id"])) & segments.day.eq(item["day"]) & segments.task.isin(["emotion-video", "resting-state"])].to_dict("records"):
                file_paths.update([row["bdf_path"], row["map_path"]])
        missing = sorted(file_paths - set(remote))
        if missing:
            raise ValueError("Pilot paths absent from pinned remote inventory")
        manifest = {"repo_id": remote_info["repo_id"], "revision": remote_info["revision"],
                    "selection": "One session per participant; round-robin cohorts; highest subjective, disagreement, rating coverage within cohort. Deliberate pilot, not population sample.",
                    "participants": selected, "files": [{"path": p, "size": remote[p]} for p in sorted(file_paths)],
                    "total_bytes": sum(remote[p] for p in file_paths),
                    "modalities": ["EEG", "GSR", "respiration"],
                    "warning": "BDF containers also carry excluded modalities. Read only allowed channels. No acquisition in this analysis."}
        write_json(out / f"pilot_{size}_internal.json", manifest)
        summaries[str(size)] = {"selected_participants": len(selected), "sessions": len(selected),
                                "cohorts": dict(Counter(int(x["cohort"]) for x in selected)),
                                "verified_matched_trials": sum(int(x["matched_trials"]) for x in selected),
                                "subjective_trials": sum(int(x["subjective_trials"]) for x in selected),
                                "valence_arousal_trials": sum(int(x["rating_trials"]) for x in selected),
                                "expected_subjective_disagreements": sum(int(x["disagreement_trials"]) for x in selected),
                                "files": len(file_paths), "bytes": manifest["total_bytes"], "GiB": manifest["total_bytes"]/2**30}
    return summaries


def figures(labels, coverage, events, videos, split_reports, folder):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220})
    outputs = []
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(folder / (name + ".png"))
        fig.savefig(folder / (name + ".pdf"))
        plt.close(fig)
        outputs.append(name + ".png")
    fractions = coverage.set_index("cohort")[["final_n", "subjective_n", "ratings_n", "dominance_n"]].div(coverage.set_index("cohort").raw_rows, axis=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for i in range(len(fractions)):
        for j in range(4):
            ax.text(j, i, f"{fractions.iloc[i,j]:.1%}", ha="center", va="center", color="white" if fractions.iloc[i,j]>.6 else "black")
    ax.set(xticks=range(4), xticklabels=["Derived final", "Subjective #1", "Valence + arousal", "Dominance"], yticks=range(len(fractions)), yticklabels=fractions.index.astype(int), ylabel="Cohort", title="Target availability / ALL raw trial rows per cohort")
    fig.colorbar(im, ax=ax, label="Fraction of raw rows")
    finish(fig, "01_target_coverage")
    distributions = pd.DataFrame({s: labels[s].value_counts().reindex(EMOTIONS, fill_value=0) / labels[s].notna().sum() for s in SOURCES})
    fig, ax = plt.subplots(figsize=(11, 5))
    distributions.plot.bar(ax=ax)
    ax.set(ylabel="Fraction among available source labels", title="Emotion sources have different coverage and dependencies")
    ax.legend([f"{s.replace('_emotion_label','').replace('_emotion_1','')} (n={labels[s].notna().sum():,})" for s in SOURCES], fontsize=8)
    finish(fig, "02_emotion_sources")
    pair = labels.dropna(subset=["expected_emotion_label", "self_reported_emotion_1"])
    confusion = pd.crosstab(pair.expected_emotion_label, pair.self_reported_emotion_1).reindex(index=EMOTIONS, columns=EMOTIONS, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(confusion.div(confusion.sum(axis=1), axis=0), cmap="magma", vmin=0, vmax=1)
    ax.set(xticks=range(12), xticklabels=EMOTIONS, yticks=range(12), yticklabels=EMOTIONS, xlabel="First subjective emotion", ylabel="Expected emotion", title=f"Expected → subjective consistency (paired n={len(pair):,}); row-normalized")
    ax.tick_params(axis="x", rotation=60)
    fig.colorbar(im, ax=ax, label="Row fraction")
    finish(fig, "03_expected_subjective")
    ratings = labels.dropna(subset=RATINGS[:2])
    fig, ax = plt.subplots(figsize=(7, 5))
    hist = ax.hist2d(ratings.rating_valence, ratings.rating_arousal, bins=np.arange(.5,10.5,1), cmap="viridis")
    ax.set(xlabel="Valence (1–9)", ylabel="Arousal (1–9)", title=f"Joint reported ratings, paired n={len(ratings):,}", xticks=range(1,10), yticks=range(1,10))
    fig.colorbar(hist[3], ax=ax, label="Trial rows")
    finish(fig, "04_valence_arousal")
    fig, ax = plt.subplots(figsize=(7,5))
    valid = videos[videos.rating_n.ge(5)]
    im = ax.scatter(valid.valence_sd, valid.arousal_sd, c=valid.subjective_modal_share, s=np.clip(valid.rating_n/3, 8, 90), cmap="viridis", vmin=0, vmax=1, alpha=.7)
    ax.set(xlabel="Within-video valence SD", ylabel="Within-video arousal SD", title=f"Response variation for the same stimulus ({len(valid)} videos, ≥5 rating pairs)")
    fig.colorbar(im, ax=ax, label="Dominant subjective emotion fraction")
    finish(fig, "05_within_video_variation")
    fig, ax = plt.subplots(figsize=(8,4))
    cohort_labels=events.cohort.astype('string').fillna('unassigned')
    pd.crosstab(cohort_labels, events.timing_status).plot.bar(stacked=True, ax=ax)
    ax.set(ylabel="Media events", xlabel="Cohort", title=f"Metadata event containment in emotion-video segments (n={len(events):,})")
    finish(fig, "06_metadata_timing")
    fig, ax = plt.subplots(figsize=(8,4))
    pd.DataFrame({s:{p:details["subjective_n"] for p, details in r["partitions"].items()} for s,r in split_reports.items()}).T.plot.bar(stacked=True,ax=ax)
    ax.set(ylabel="Rows with subjective target", xlabel="Split scheme", title="Frozen identifier-only splits: retained and excluded subjective targets")
    finish(fig, "07_split_coverage")
    return outputs


def run(data, out):
    out.mkdir(parents=True, exist_ok=True)
    figures_path = out / "figures"
    figures_path.mkdir(exist_ok=True)
    if (data / "dataset_revision.txt").read_text().strip() != REVISION:
        raise ValueError("Unexpected dataset revision declaration")
    remote_info = json.loads((data / "remote_files.json").read_text())
    if remote_info["revision"] != REVISION:
        raise ValueError("Remote inventory is not pinned")
    remote = {f["path"]:f["size"] for f in remote_info["files"]}
    labels = pd.read_csv(data / "labels_train.csv", na_values=["TESTSUBJECT"])
    raw = pd.read_csv(data / "labels_train.csv", dtype="string")
    people = pd.read_csv(data / "participants_train.csv", na_values=["TESTSUBJECT"])
    raw_people = pd.read_csv(data / "participants_train.csv", dtype="string")
    catalog = pd.read_csv(data / "videos/videos.csv", na_values=["TESTSUBJECT"])
    markers = pd.read_csv(data / "markers.csv")
    if people.participant_id.duplicated().any() or catalog.video.duplicated().any():
        raise ValueError("Ambiguous demographic/catalog join")
    legacy = table_audit(data, out)
    labels["sentinel_row"] = raw.eq("TESTSUBJECT").any(axis=1)
    labels["rating_pair"] = labels[RATINGS[:2]].notna().all(axis=1)
    coverage = labels.groupby("cohort").agg(raw_rows=("video","size"), participant_ids=("participant_id","nunique"),
        sentinel_rows=("sentinel_row","sum"), sessions_with_day=("day","count"),
        final_n=("final_emotion_label","count"), subjective_n=("self_reported_emotion_1","count"),
        ratings_n=("rating_pair","sum"), dominance_n=("rating_dominance","count")).reset_index()
    save(coverage, out, "cohort_target_coverage")
    save(labels.groupby(["cohort","participant_id","day"], dropna=False).agg(trials=("video","size"), subjective=("self_reported_emotion_1","count"), ratings=("rating_pair","sum")).reset_index(), out,"session_trial_counts_internal")
    save(people.groupby("cohort",dropna=False).agg(raw_rows=("participant_id","size"), age_available=("age","count"), age_mean=("age","mean"), age_sd=("age","std"), gender_available=("gender","count")).reset_index(),out,"demographics_by_cohort")
    save(people.groupby(["cohort","gender"],dropna=False).size().rename("participants").reset_index(),out,"gender_by_cohort")
    save(labels.groupby(["cohort","day"],dropna=False).size().rename("trial_rows").reset_index(),out,"trials_by_day_cohort")
    save(raw.drop(columns="cohort").eq("TESTSUBJECT").groupby(raw.cohort).sum().reset_index(),out,"sentinel_fields_by_cohort")
    comparison = {}
    for a,b in [(SOURCES[0],SOURCES[1]),(SOURCES[0],SOURCES[2]),(SOURCES[1],SOURCES[2]),(SOURCES[3],SOURCES[2]),(SOURCES[3],SOURCES[1])]:
        comparison[a+"__"+b] = disagreement(labels,a,b)
        comparison[a+"__"+b].update(clustered_disagreement_interval(labels,a,b))
        paired=labels.dropna(subset=[a,b]).copy();paired["disagree"]=paired[a].ne(paired[b])
        for groups,name in [(["cohort"],"cohort"),(["video"],"video"),(["video_theme"],"theme"),(["flagged_outliers"],"flag")]:
            save(paired.groupby(groups,dropna=False).agg(paired_n=("disagree","size"),disagree_n=("disagree","sum"),disagree_fraction=("disagree","mean")).reset_index(),out,f"disagreement_{a}_{b}_by_{name}")
    for s in SOURCES:
        save(labels.groupby(["cohort",s],dropna=False).size().rename("n").reset_index(),out,f"cohort_{s}")
    save(labels.groupby(["cohort","expected_emotion_source"],dropna=False).size().rename("n").reset_index(),out,"expected_source_by_cohort")
    save(labels.groupby(["final_emotion_label","flagged_outliers"],dropna=False).size().rename("n").reset_index(),out,"flags_by_final_emotion")
    for field in RATINGS:
        for group in ["cohort","participant_id","video","self_reported_emotion_1","expected_emotion_label"]:
            save(labels.groupby(group,dropna=False)[field].agg(["count","mean","std","min","max"]).reset_index(),out,f"{field}_by_{group}")
    order_stats=[]
    for cohort,group in labels.groupby('cohort'):
        row={'cohort':cohort,'raw_rows':len(group),'available_order':int(group.video_presentation_order.notna().sum()),'order_min':group.video_presentation_order.min(),'order_max':group.video_presentation_order.max()}
        for rating in RATINGS[:2]:
            pair=group[['video_presentation_order',rating]].dropna()
            row[rating+'_paired_n']=len(pair)
            row[rating+'_order_spearman']=pair.corr(method='spearman').iloc[0,1] if len(pair)>2 else np.nan
        order_stats.append(row)
    save(pd.DataFrame(order_stats),out,'order_associations_by_cohort')
    save(labels.groupby(["cohort","video_presentation_order"],dropna=False).agg(n=("video","size"),valence=("rating_valence","mean"),arousal=("rating_arousal","mean")).reset_index(),out,"presentation_order_by_cohort")
    within_cohort_video = labels.groupby(['cohort','video']).agg(participants=('participant_id','nunique'),rating_n=('rating_pair','sum'),valence_sd=('rating_valence','std'),arousal_sd=('rating_arousal','std'),subjective_categories=('self_reported_emotion_1','nunique')).reset_index()
    save(within_cohort_video,out,'within_video_cohort_responses')
    labels['video_cohort'] = labels.cohort.astype(str) + ':' + labels.video
    videos=labels.groupby("video").agg(trials=("video","size"),participants=("participant_id","nunique"),cohorts=("cohort","nunique"),
        rating_n=("rating_pair","sum"),valence_mean=("rating_valence","mean"),valence_sd=("rating_valence","std"),
        arousal_mean=("rating_arousal","mean"),arousal_sd=("rating_arousal","std"),subjective_n=("self_reported_emotion_1","count"),subjective_categories=("self_reported_emotion_1","nunique")).reset_index()
    modal=labels.dropna(subset=[SOURCES[2]]).groupby("video")[SOURCES[2]].value_counts().groupby(level=0).max()
    videos["subjective_modal_share"]=videos.video.map(modal)/videos.subjective_n.replace(0,np.nan)
    save(videos,out,"within_video_responses")
    joined_catalog=labels.merge(catalog[["video","duration_s","video_theme"]],on="video",how="left",suffixes=("","_catalog"),validate="many_to_one",indicator=True)
    catalog_checks={"unmatched_annotation_rows":int(joined_catalog._merge.ne("both").sum()),"catalog_videos":len(catalog),"annotation_videos":labels.video.nunique(),"catalog_videos_without_trials":int((~catalog.video.isin(labels.video)).sum()),"theme_mismatch_available_pairs":int((joined_catalog.video_theme.notna() & joined_catalog.video_theme_catalog.notna() & joined_catalog.video_theme.ne(joined_catalog.video_theme_catalog)).sum())}
    repeated=labels.groupby(["participant_id","video"],dropna=False).size()
    sessions,segments,events,joined,meta_paths,event_inventory=metadata_inventory(data,out,labels,people,remote)
    split_reports={}
    split_dir=out/"splits_internal";split_dir.mkdir(exist_ok=True)
    for scheme in ("participant","video","joint"):
        assignment=generate(labels,scheme)
        save(assignment,split_dir,scheme)
        split_reports[scheme]=audit(labels,assignment,scheme)
        verified_rows=joined.loc[joined.join_reason.eq('matched_full'),'row_id']
        signal_support={}
        for partition in ['train','validation','test','excluded']:
            indices=assignment.loc[assignment.split.eq(partition) & assignment.row_id.isin(verified_rows),'row_id']
            subset=labels.loc[indices]
            signal_support[partition]={'metadata_matched_rows':len(subset),'subjective_n':int(subset.self_reported_emotion_1.notna().sum()),'ratings_n':int(subset.rating_pair.sum()),'subjective_classes':subset.self_reported_emotion_1.value_counts().to_dict()}
        split_reports[scheme]['full_metadata_event_support']=signal_support
    # Connected components are assessed without targets.
    parents={}
    def find(x):
        parents.setdefault(x,x)
        while parents[x]!=x:
            parents[x]=parents[parents[x]];x=parents[x]
        return x
    for p,v in labels[["participant_id","video"]].drop_duplicates().itertuples(index=False,name=None):
        parents[find("p:"+p)]=find("v:"+v)
    components=Counter(find(x) for x in list(parents))
    pilot=pilot_manifests(labels,joined,sessions,segments,remote_info,out)
    plots=figures(labels,coverage,events,videos,split_reports,figures_path)
    complete=labels[KEY].notna().all(axis=1)
    marker_pairs=set(map(tuple,markers[["Start Marker","End Marker"]].values))
    counts={"raw_trials":len(labels),"sentinel_trials":int(labels.sentinel_row.sum()),"participant_table_rows":len(people),
        "sentinel_participant_rows":int(raw_people.eq("TESTSUBJECT").any(axis=1).sum()),"trial_participant_ids":labels.participant_id.nunique(),
        "nonsentinel_trial_participant_ids":labels.loc[~labels.sentinel_row,"participant_id"].nunique(),
        "labeled_participant_ids":labels.loc[labels.final_emotion_label.notna(),"participant_id"].nunique(),
        "subjective_participant_ids":labels.loc[labels.self_reported_emotion_1.notna(),"participant_id"].nunique(),
        "rating_participant_ids":labels.loc[labels.rating_pair,"participant_id"].nunique(),
        "final_target_n":int(labels.final_emotion_label.notna().sum()),"subjective_target_n":int(labels.self_reported_emotion_1.notna().sum()),
        "rating_pair_n":int(labels.rating_pair.sum()),"dominance_n":int(labels.rating_dominance.notna().sum()),
        "annotation_sessions_known_day":len(labels.dropna(subset=["day"])[["participant_id","day"]].drop_duplicates()),
        "incomplete_trial_keys":int((~complete).sum()),"duplicate_complete_trial_key_rows":int(labels.loc[complete].duplicated(KEY,keep=False).sum()),
        "trials_missing_demographic_id":int((~labels.participant_id.isin(people.participant_id)).sum()),
        "participant_ids_in_multiple_cohorts":int(labels.groupby("participant_id").cohort.nunique().gt(1).sum()),
        "participant_table_rows_without_trial_ids":int((~people.participant_id.isin(labels.participant_id)).sum()),
        "repeated_participant_video_pairs":int(repeated.gt(1).sum()),"repeat_excess_rows":int((repeated-1).clip(lower=0).sum()),
        "videos_shared_across_cohorts":int(videos.cohorts.gt(1).sum()),
        "videos_with_multiple_subjective_categories":int(videos.subjective_categories.gt(1).sum()),
        "videos_with_at_least_5_rating_pairs":int(videos.rating_n.ge(5).sum()),
        "median_within_video_valence_sd_ge5":videos.loc[videos.rating_n.ge(5),"valence_sd"].median(),
        "median_within_video_arousal_sd_ge5":videos.loc[videos.rating_n.ge(5),"arousal_sd"].median(),
        "cohort_video_cells_ge5_participants":int(within_cohort_video.participants.ge(5).sum()),
        "cohort_video_cells_ge5_with_multiple_subjective_categories":int((within_cohort_video.participants.ge(5) & within_cohort_video.subjective_categories.gt(1)).sum()),
        "median_within_cohort_video_arousal_sd_ge5":within_cohort_video.loc[within_cohort_video.participants.ge(5),'arousal_sd'].median(),
        "median_within_cohort_video_valence_sd_ge5":within_cohort_video.loc[within_cohort_video.participants.ge(5),'valence_sd'].median(),
        "in_sample_video_modal_subjective_fraction":float(modal.sum()/labels.self_reported_emotion_1.notna().sum()),
        "global_modal_subjective_fraction":float(labels.self_reported_emotion_1.value_counts().max()/labels.self_reported_emotion_1.notna().sum()),
        "flagged_trials":int(labels.flagged_outliers.eq(1).sum()),
        "gender_available_participants":int(people.gender.notna().sum()),"age_available_participants":int(people.age.notna().sum()),
        "participant_age_summary":people.age.describe().to_dict(),
        "videos":len(videos),"themes":labels.video_theme.nunique(),"unknown_emotion_values":{s:int((labels[s].notna() & ~labels[s].isin(EMOTIONS)).sum()) for s in SOURCES},
        "invalid_marker_pairs":sum((a,b) not in marker_pairs for a,b in labels[["start_marker","end_marker"]].itertuples(index=False,name=None))}
    rating_metrics={r:{"available":int(labels[r].notna().sum()),"range":[labels[r].min(),labels[r].max()],"outside_1_9":int((labels[r].notna() & ~labels[r].between(1,9)).sum()),
                       "by_participant":variance_decomposition(labels,r,"participant_id"),"by_video":variance_decomposition(labels,r,"video"),"by_video_cohort":variance_decomposition(labels,r,"video_cohort")} for r in RATINGS}
    rating_metrics["valence_arousal_pearson"]=labels[RATINGS[:2]].corr().iloc[0,1]
    sensitivity={}
    for name,subset in [("all_available",labels),("unflagged_only",labels[labels.flagged_outliers.eq(0)]),("flagged_only",labels[labels.flagged_outliers.eq(1)])]:
        sensitivity[name]={"rows":len(subset),"subjective_n":int(subset.self_reported_emotion_1.notna().sum()),"expected_subjective":disagreement(subset,SOURCES[1],SOURCES[2]),"default_subjective":disagreement(subset,SOURCES[0],SOURCES[2])}
    metadata={"files":len(meta_paths),"local_bytes":sum(p.stat().st_size for p in meta_paths),"participant_ids":sessions.participant_id.nunique(),"unique_sessions":len(sessions),
        "segments_by_task":segments.task.value_counts().to_dict(),"missing_task_sessions":{task:int((~sessions['has_'+task]).sum()) for task in ['resting-state','emotion-video','artefact']},
        "video_events":len(events),"unique_video_events":len(events.drop_duplicates(['participant_id','day','start_marker'])),
        "event_duration_counts":events.duration_s.value_counts(dropna=False).to_dict(),"timing_status":events.timing_status.value_counts().to_dict(),
        "annotation_join_reasons":joined.join_reason.value_counts().to_dict(),
        "available_final_annotation_joins":joined.loc[joined.final_emotion_label.notna(),'join_reason'].value_counts().to_dict(),
        "subjective_annotation_joins":joined.loc[joined.self_reported_emotion_1.notna(),'join_reason'].value_counts().to_dict(),
        "rating_pair_annotation_joins":joined.loc[joined.rating_pair,'join_reason'].value_counts().to_dict(),
        "fully_matched_subjective_participant_ids":joined.loc[joined.join_reason.eq('matched_full') & joined.self_reported_emotion_1.notna(),'participant_id'].nunique(),
        "fully_matched_rating_participant_ids":joined.loc[joined.join_reason.eq('matched_full') & joined.rating_pair,'participant_id'].nunique(),
        "unmatched_metadata_events":len(events)-joined.event_video.notna().sum(),
        "remote_missing_bdfs":int(segments.remote_bdf_bytes.isna().sum()),"remote_missing_maps":int(segments.remote_map_bytes.isna().sum()),
        "empty_supplied_event_indices_segments":int(segments.event_indices_n.eq(0).sum()),
        "nonpositive_segment_duration":int(segments.duration_s.le(0).sum()),"nonpositive_segment_samples":int(segments.n_samples.le(0).sum()),
        "protocol_sessions":sessions.protocol.value_counts().to_dict(),"rating_tools_media_events":events.rating_tool.value_counts(dropna=False).to_dict(),
        "segment_duration_summary":{task:g.duration_s.describe().to_dict() for task,g in segments.groupby('task')},
        "max_alignment_residual_s":segments.alignment_residual_s.max(),
        "metadata_ids_not_in_demographics":int((~sessions.participant_id.isin(people.participant_id)).sum()),
        "metadata_cohort_unassigned_sessions":int(sessions.cohort.isna().sum()),
        "annotations_metadata_video_mismatches":int((joined.event_video.notna() & joined.video.ne(joined.event_video)).sum()),
        "no_event_match_missing_session":int((joined.join_reason.eq('no_event_match') & ~joined.metadata_session_present).sum()),
        "no_event_match_existing_session":int((joined.join_reason.eq('no_event_match') & joined.metadata_session_present).sum()),
        "max_partial_uncovered_s":float((events.loc[events.timing_status.eq('partial'),'duration_s']-events.loc[events.timing_status.eq('partial'),'covered_s']).max()),
        "segment_samples_implied_rate_min":float(((segments.n_samples-1)/segments.duration_s).min()),
        "segment_samples_implied_rate_max":float(((segments.n_samples-1)/segments.duration_s).max())}
    rest_keys=set(map(tuple,sessions.loc[sessions['has_resting-state'],['participant_id','day']].to_numpy()))
    has_rest=pd.Series([(p,d) in rest_keys for p,d in joined[['participant_id','day']].itertuples(index=False,name=None)],index=joined.index)
    rest_matched=joined[joined.join_reason.eq('matched_full') & has_rest]
    metadata['full_event_and_rest_rating_n']=int(rest_matched.rating_pair.sum())
    metadata['full_event_and_rest_subjective_n']=int(rest_matched.self_reported_emotion_1.notna().sum())
    metadata.update(event_inventory)
    heldout_ids=set(labels.loc[labels.sentinel_row,'participant_id'])
    metadata['sentinel_trial_ids_with_metadata']=len(heldout_ids & set(sessions.participant_id))
    # Canonical provenance: pinned remote inventory and local download cache commit stamps.
    inputs=[data/x for x in ['labels_train.csv','participants_train.csv','markers.csv','videos/videos.csv']]+meta_paths
    input_manifest=[];revision_counts=Counter()
    for path in inputs:
        cache=data/'.cache/huggingface/download'/Path(str(path.relative_to(data))+'.metadata')
        stamp=cache.read_text().splitlines()[0] if cache.exists() else 'UNVERIFIED_LOCAL_FILE'
        revision_counts[stamp]+=1
        input_manifest.append({'path':str(path.relative_to(data)),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'download_cache_revision':stamp})
    write_json(out/'input_provenance_internal.json',input_manifest)
    sources=list((ROOT/'scripts/eda').glob('*.py'))+list((ROOT/'scripts/validation').glob('*.py'))
    result={"generated_at":datetime.now(ZoneInfo('Europe/Paris')).isoformat(timespec='seconds'),"dataset_revision":REVISION,
        "code_revision":subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip(),
        "source_hashes":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "software":{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','matplotlib','huggingface-hub']},
        "python":sys.version,"seed":11,"download_cache_revision_counts":dict(revision_counts),
        "counts":counts,"cohort_coverage":coverage.to_dict('records'),"disagreements":comparison,
        "ratings":rating_metrics,"flag_sensitivity":sensitivity,"catalog":catalog_checks,"metadata":metadata,
        "splits":split_reports,"participant_video_connected_components":len(components),
        "largest_component_nodes":max(components.values()),"pilot_options":pilot,"figures":plots,
        "limitations":["No BDF contents inspected; coverage is metadata-declared","Ten-second event durations need organizer validation against variable-length stimuli",
                       "No person linkage across cohort IDs","Final labels depend on annotation inputs","All outputs internal; plots require disclosure review",
                       "In-sample video modes describe confounding, not predictive generalization","Pilot selection favors target richness and is not a representative sample"],
        "legacy_table_audit":legacy}
    write_json(out/'population_aggregate_internal.json',result)
    print(f'Population analysis complete: {len(labels):,} trials; {len(meta_paths)} metadata files; {len(plots)} figures. No BDF reads.')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--out',type=Path,default=ROOT/'reports/eda')
    args=parser.parse_args()
    run(args.data,args.out)
