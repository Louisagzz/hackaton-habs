"""Frozen-training exposure history, chronology and paired waveform inventory."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyedflib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/features'))
from pilot import marker_index, ONSET_TOLERANCE_S
from download_pilot import inventory
from remote_inventory import REVISION

KEY = ['participant_id', 'day', 'start_marker', 'end_marker', 'video']
TASKS = ('emotion-video', 'resting-state')
PRIVATE = ROOT / 'reports/research/crossday_private'


def save_private(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    path.chmod(0o600)


def distribution(values):
    values = list(values)
    return dict(min=min(values), median=float(np.median(values)), max=max(values),
                total=sum(values)) if values else {}


def load_annotations(labels, splits, split_col):
    raw = pd.read_csv(labels, dtype='string').reset_index(names='row_id')
    assignments = pd.read_csv(splits, dtype='string')
    assignments['row_id'] = assignments.row_id.astype(int)
    sp = assignments.set_index('row_id').sort_index()
    if not sp.index.equals(pd.Index(raw.row_id, name='row_id')):
        raise ValueError('Frozen split must cover the original annotation rows exactly')
    original, frozen = raw.set_index('row_id')[KEY].copy(), sp[KEY].copy()
    for frame in (original, frozen):
        frame['day'] = pd.to_numeric(frame.day, errors='raise').astype(float)
    if not original.equals(frozen):
        raise ValueError('Frozen split identity differs from original annotation identity')
    if not sp[split_col].isin(['train', 'validation', 'test', 'excluded']).all():
        raise ValueError('Invalid frozen participant split')
    groups = sp.loc[sp[split_col].ne('excluded')]
    if groups.groupby('participant_id')[split_col].nunique().gt(1).any():
        raise ValueError('Conflicting participant split assignments')
    train = sp[split_col].eq('train')
    ids = set(sp.loc[train, 'participant_id'])
    # Keep exposure covariates even when a row was excluded or its labels were withheld.
    columns = ['row_id', *KEY, 'cohort', 'video_theme', 'video_presentation_order']
    exposure = raw.loc[raw.participant_id.isin(ids), columns].copy()
    out = exposure.merge(raw.loc[train.to_numpy(), ['row_id', 'rating_arousal']],
                         on='row_id', how='left', validate='one_to_one')
    for col in ['day', 'start_marker', 'end_marker', 'video_presentation_order', 'rating_arousal']:
        out[col] = pd.to_numeric(out[col], errors='coerce').astype(float)
    for col in ['day', 'start_marker', 'end_marker', 'video_presentation_order']:
        if not out[col].dropna().mod(1).eq(0).all():
            raise ValueError(f'Noninteger trial identity or order in {col}')
    out['scorable'] = out.rating_arousal.between(1, 9) & out.video.notna() & (
        out.video_theme.notna() & out.video_theme.ne('TESTSUBJECT')) & out.day.notna()
    return out, ids


@dataclass
class Session:
    protocol: str
    metadata: str
    segments: dict
    events: list

    def paths(self, task):
        segment = self.segments[task]
        parent = Path(self.metadata).parent
        return [str(parent / segment[field]) for field in ('file', 'record_map')]

    @property
    def rest_prevideo(self):
        rest = self.segments.get('resting-state')
        video = self.segments.get('emotion-video')
        return bool(rest and video and rest['duration_s'] >= 25 and
                    rest['metadata_time_origin_s'] + rest['duration_s'] <=
                    video['metadata_time_origin_s'] + 1e-6)


def load_inventory(data):
    remote = json.loads((data / 'remote_files.json').read_text())
    if remote['revision'] != REVISION or (data / 'dataset_revision.txt').read_text().strip() != REVISION:
        raise ValueError('Incorrect pinned data revision')
    sizes = {f['path']: f['size'] for f in remote['files']}
    maps = {}
    for path in sorted((data / 'PREPROCESSED').rglob('*.record_map')):
        rel = str(path.relative_to(data))
        if path.stat().st_size != sizes[rel]:
            raise ValueError('Cached record map differs in size from pinned inventory')
        mapping = json.loads(path.read_text())
        if mapping['event_storage'] != ['TAL']:
            raise ValueError('Unexpected record-map event storage')
        maps[rel] = int(mapping['TotalSamples'])
    sessions = {}
    referenced_maps = set()
    for path in sorted((data / 'PREPROCESSED').rglob('*_metadata.json')):
        rel = str(path.relative_to(data))
        if path.stat().st_size != sizes[rel]:
            raise ValueError('Cached metadata differs in size from pinned inventory')
        doc = json.loads(path.read_text())
        export = doc['dataset_export']
        day = int(re.fullmatch(r'day(\d+)', str(export['day'])).group(1))
        key = (export['participant_id'], day)
        if export['source'] != 'PREPROCESSED' or key in sessions:
            raise ValueError('Unexpected source or duplicate session')
        events = []
        for idx, event in enumerate(doc['events']):
            if event.get('media_file'):
                events.append((idx, int(event['marker_id']), Path(event['media_file']).name,
                               event['onset_s'], event['duration_s']))
        session = Session(export['protocol'], rel, export['segments'], events)
        for task, seg in session.segments.items():
            bdf, mapping = session.paths(task)
            if (Path(bdf).with_suffix('.record_map').as_posix() != mapping or
                    maps[mapping] != int(seg['n_samples']) or bdf not in sizes):
                raise ValueError('Metadata/record-map/BDF identity mismatch')
            referenced_maps.add(mapping)
        sessions[key] = session
    if set(maps) != referenced_maps:
        raise ValueError('Unreferenced local record maps')
    expected_small = {p for p in sizes if p.startswith('PREPROCESSED/') and
                      p.endswith(('.record_map', '_metadata.json'))}
    if expected_small != referenced_maps | {s.metadata for s in sessions.values()}:
        raise ValueError('Missing pinned metadata or record maps')
    return remote, sessions, {'metadata_jsons': len(sessions), 'record_maps': len(maps),
                              'metadata_multiday_ids': sum(n >= 2 for n in
                                                           Counter(pid for pid, _ in sessions).values())}


def join_ledger(rows, joins, labels):
    j = pd.read_csv(joins, usecols=['row_id', *KEY, 'cohort', 'join_reason'], dtype='string')
    j['row_id'] = j.row_id.astype(int)
    if sorted(j.row_id) != list(range(len(pd.read_csv(labels, usecols=['participant_id'])))):
        raise ValueError('Ledger row IDs must cover original annotation file exactly')
    for col in ['day', 'start_marker', 'end_marker']:
        j[col] = pd.to_numeric(j[col], errors='coerce').astype(float)
    cols = [*KEY, 'cohort']
    j = j.set_index('row_id').reindex(rows.row_id)
    if not j[cols].equals(rows.set_index('row_id')[cols]):
        raise ValueError('Join ledger identity differs from annotation rows')
    return rows.row_id.map(j.join_reason)


def temporal_rows(rows, sessions, data, remote):
    """Validate order anchors. Cache-local BDF reads are limited to annotations."""
    sizes = {f['path']: f['size'] for f in remote['files']}
    out = rows.assign(meta_onset=np.nan, metadata_event=-1, window_in_segment=False,
                      order=np.nan, order_source='', order_exclusion='')
    audit = Counter()
    for key, group in out.groupby(['participant_id', 'day']):
        session = sessions.get(key)
        known = defaultdict(list)
        if session:
            for event in session.events:
                known[(event[1], event[2])].append(event)
        for row in group.itertuples():
            matches = known[(row.start_marker, row.video)]
            if len(matches) == 1 and math.isfinite(matches[0][3]):
                idx, _, _, onset, _ = matches[0]
                out.loc[row.Index, ['meta_onset', 'metadata_event']] = [onset, idx]
                segment = session.segments.get('emotion-video')
                if segment:
                    relative = onset - segment['metadata_time_origin_s']
                    out.at[row.Index, 'window_in_segment'] = 0 <= relative + 1 and relative + 9 <= segment['duration_s']
        group = out.loc[group.index]
        scores = group.loc[group.scorable]
        if scores.empty:
            continue
        anchors = group.dropna(subset=['meta_onset', 'video_presentation_order'])
        ann = 'video_presentation_order'
        meta = 'meta_onset'
        anchor_order = anchors.sort_values(ann)[meta]
        # Repeated anchors also make the two chronological descriptions ambiguous.
        if anchors[ann].duplicated().any() or not anchor_order.is_monotonic_increasing or anchor_order.duplicated().any():
            out.loc[group.index, 'order_exclusion'] = 'metadata_annotation_order_conflict'
            audit['metadata_annotation_order_conflict'] += 1
            continue
        if session and 'emotion-video' in session.segments:
            bdf, _ = session.paths('emotion-video')
            path = data / bdf
            if path.is_file() and path.stat().st_size == sizes[bdf]:
                with pyedflib.EdfReader(str(path)) as reader:
                    times, _, texts = reader.readAnnotations()
                tal = marker_index(times, texts)
                origin = session.segments['emotion-video']['metadata_time_origin_s']
                audit['TAL_checked_training_sessions'] += 1
                fail = False
                for row in group.dropna(subset=[meta]).itertuples():
                    starts = tal.get(int(row.start_marker), [])
                    audit['TAL_checked_annotation_rows'] += 1
                    if len(starts) != 1 or abs(starts[0] - (row.meta_onset - origin)) > ONSET_TOLERANCE_S:
                        audit['TAL_failed_annotation_rows'] += 1
                        fail = True
                if fail:
                    out.loc[group.index, 'order_exclusion'] = 'TAL_onset_conflict'
                    audit['TAL_onset_conflict'] += 1
    return out, dict(audit)


def order_population(rows, matched):
    """Choose one clock per session, with no imputed order or rating tie breaks."""
    mask = rows.scorable
    if matched:
        mask = mask & rows.join_reason.eq('matched_full') & rows.window_in_segment
    eligible = rows.loc[mask].copy()
    for _, group in eligible.groupby(['participant_id', 'day'], sort=False):
        ids = group.index
        if group.order_exclusion.ne('').any():
            continue
        for clock in ('meta_onset', 'video_presentation_order'):
            if matched and clock != 'meta_onset':
                continue
            if group[clock].notna().all() and group[clock].is_unique:
                eligible.loc[ids, 'order'] = group[clock]
                eligible.loc[ids, 'order_source'] = clock
                break
        else:
            eligible.loc[ids, 'order_exclusion'] = 'incomplete_or_duplicate_order'
    return eligible


@dataclass
class Task:
    pid: str
    cohort: str
    days: tuple
    eligible_trials: tuple
    earlier: pd.DataFrame
    fresh: pd.DataFrame
    query: pd.DataFrame

    @property
    def budget(self):
        return min(len(self.earlier), len(self.fresh))


def novel_queries(history, later, day, sessions, pid):
    """Compare to both source inventories, including unmatched and unscored exposures."""
    past = set(history.loc[history.day.lt(day) | history.day.isna(), 'video'].dropna())
    for (p, d), session in sessions.items():
        if p == pid and d < day:
            past.update(event[2] for event in session.events)
    same = history.loc[history.day.eq(day)].groupby('video')
    session = sessions.get((pid, day))
    metadata = defaultdict(list)
    if session:
        for event in session.events:
            metadata[event[2]].append(event)
    kept = []
    for row in later.itertuples():
        if row.video in past:
            continue
        for prev in same.get_group(row.video).itertuples():
            if prev.row_id == row.row_id:
                continue
            if pd.notna(prev.meta_onset) and pd.notna(row.meta_onset):
                if prev.meta_onset > row.meta_onset:
                    continue
            elif (pd.notna(prev.video_presentation_order) and pd.notna(row.video_presentation_order)
                  and prev.video_presentation_order > row.video_presentation_order):
                continue
            break
        else:
            if all(event[0] == row.metadata_event or (
                    pd.notna(row.meta_onset) and pd.notna(event[3]) and event[3] > row.meta_onset)
                   for event in metadata[row.video]):
                kept.append(row.Index)
    return later.loc[kept].drop_duplicates('video')


def build_tasks(population, rows, sessions, ks, min_query, heldout_videos=None):
    grouped = {pid: g for pid, g in population.groupby('participant_id')}
    tasks, skips, pairs = [], Counter(), []
    for pid, history in rows.groupby('participant_id'):
        group = grouped.get(pid)
        if group is None:
            skips['no_rated_eligible_rows'] += 1
            continue
        days = [(int(day), g.sort_values('order')) for day, g in group.groupby('day')
                if len(g) >= min_query and g.order.notna().all()]
        if len(days) < 2:
            skips['fewer_than_two_ordered_days_with_min_arousal_trials'] += 1
            continue
        (d0, first), (d1, later) = days[:2]
        seen0 = set(history.loc[history.day.eq(d0), 'video'].dropna())
        seen1 = set(history.loc[history.day.eq(d1), 'video'].dropna())
        for seen, day in [(seen0, d0), (seen1, d1)]:
            if (pid, day) in sessions:
                seen.update(e[2] for e in sessions[pid, day].events)
        pairs.append((pid, str(first.cohort.iloc[0]), d0, d1, len(first), len(later),
                      len(seen0 & seen1), len(seen0 | seen1)))
        novel = novel_queries(history, later, d1, sessions, pid)
        earlier_calibration, later_calibration = first, later
        if heldout_videos is not None:
            novel = novel.loc[novel.video.isin(heldout_videos)]
            earlier_calibration = first.loc[~first.video.isin(heldout_videos)]
            later_calibration = later.loc[~later.video.isin(heldout_videos)]
        if len(novel) < min_query:
            skips['insufficient_novel_query_trials'] += 1
            continue
        cutoff = novel.iloc[-min_query].order
        budget = min(max(ks), len(earlier_calibration), int(later_calibration.order.lt(cutoff).sum()))
        fresh = later_calibration.iloc[:budget]
        query = novel.loc[novel.order.gt(fresh.order.iloc[-1])] if budget else novel
        tasks.append(Task(pid, str(first.cohort.iloc[0]), (d0, d1), (len(first), len(later)),
                          earlier_calibration.iloc[:budget], fresh, query))
    return tasks, dict(skips), pairs


def coverage(population, tasks, pairs, rows, sessions, ks):
    rated = population.groupby(['participant_id', 'day']).size()
    groups = rated.groupby(level=0).size()
    counts = Counter()
    for pid, cohort, d0, d1, *_ in pairs:
        e, l = [sessions.get((pid, d)) for d in (d0, d1)]
        has_e, has_l = [bool(s and 'resting-state' in s.segments) for s in (e, l)]
        counts['earlier_rest'] += has_e
        counts['later_rest'] += has_l
        counts['both_rest'] += has_e and has_l
        counts['both_prevideo_rest_25s'] += bool(e and l and e.rest_prevideo and l.rest_prevideo)
    panel = [t for t in tasks if t.budget >= max(ks)]
    q = pd.concat([t.query for t in panel]) if panel else population.iloc[:0]
    matched_days = rows.loc[rows.join_reason.eq('matched_full')].groupby('participant_id').day.nunique()
    return dict(training_ids=int(rows.participant_id.nunique()),
                ids_with_two_matched_days=int(matched_days.ge(2).sum()) if not
                rows.join_reason.eq('not_used').all() else None,
                ids_with_two_arousal_days=int(groups.ge(2).sum()),
                ids_with_two_days_ge5_arousal=int(rated[rated.ge(5)].groupby(level=0).size().ge(2).sum()),
                ids_with_two_days_ge10_arousal=int(rated[rated.ge(10)].groupby(level=0).size().ge(2).sum()),
                ordered_pairs=len(pairs), rest=dict(counts),
                earlier_trials=distribution(p[4] for p in pairs),
                later_trials=distribution(p[5] for p in pairs),
                days_apart=distribution(p[3] - p[2] for p in pairs),
                shared_videos=distribution(p[6] for p in pairs),
                shared_video_pairs=sum(p[6] > 0 for p in pairs),
                union_videos=distribution(p[7] for p in pairs),
                pair_ids_by_cohort=dict(Counter(p[1] for p in pairs)),
                support={str(k): {'ids': sum(t.budget >= k for t in tasks),
                                  'query_trials': sum(len(t.query) for t in tasks if t.budget >= k)}
                         for k in ks},
                primary_query_videos=int(q.video.nunique()),
                primary_query_themes=int(q.video_theme.nunique()),
                primary_query_order_sources=dict(Counter(q.order_source)),
                primary_query_trials_by_cohort=dict(Counter(q.cohort)),
                primary_pair_protocols=dict(Counter(sessions[t.pid, day].protocol
                    for t in panel for day in t.days if (t.pid, day) in sessions)),
                source_videos=int(population.video.nunique()),
                source_themes=int(population.video_theme.nunique()),
                source_ids_by_cohort={str(k): int(v) for k, v in population.groupby('cohort').participant_id.nunique().items()},
                ordered_rows=int(population.order.notna().sum()),
                ordering_exclusions=population.loc[population.order.isna()]
                    .groupby('order_exclusion').size().to_dict())


def build_manifest(tasks, sessions, remote, data, k, limit):
    """Order eligible pairs by round-robin cohort, then stable participant ID."""
    queues = defaultdict(list)
    for task in tasks:
        if task.budget >= k and all(
            (task.pid, d) in sessions and sessions[task.pid, d].rest_prevideo for d in task.days
        ):
            queues[task.cohort].append(task)
    ordered = []
    while any(queues.values()):
        for cohort in sorted(queues):
            if queues[cohort]:
                ordered.append(queues[cohort].pop(0))
    sizes = {f['path']: f['size'] for f in remote['files']}
    ordered = ordered[:limit]
    selections, pairs, files = [], [], set()
    for task in ordered:
        pairs.append(dict(participant_id=task.pid, cohort=task.cohort, days=list(task.days),
                          expected_earlier_arousal_trials=task.eligible_trials[0],
                          expected_later_arousal_trials=task.eligible_trials[1],
                          earlier_calibration_row_ids=task.earlier.row_id.tolist(),
                          later_calibration_row_ids=task.fresh.row_id.tolist(),
                          later_query_row_ids=task.query.row_id.tolist()))
        for day in task.days:
            session = sessions[task.pid, day]
            selections.append(dict(participant_id=task.pid, cohort=task.cohort, day=day,
                                   protocol=session.protocol, metadata_path=session.metadata))
            files.add(session.metadata)
            for name in TASKS:
                files.update(session.paths(name))
    manifest = dict(repo_id=remote['repo_id'], revision=REVISION, participants=selections, pairs=pairs,
                    files=[dict(path=p, size=sizes[p]) for p in sorted(files)],
                    total_bytes=sum(sizes[p] for p in files))
    statuses = inventory(manifest, data) if files else []
    missing = [r for r in statuses if r['status'] == 'absent']
    status_by_path = {r['path']: r['status'] for r in statuses}
    counts = dict(ids=len(ordered), sessions=len(selections), files=len(files),
                  earlier_candidate_trials=distribution(t.eligible_trials[0] for t in ordered),
                  later_candidate_trials=distribution(t.eligible_trials[1] for t in ordered),
                  candidate_query_trials=distribution(len(t.query) for t in ordered),
                  bdf_files=sum(p.endswith('.bdf') for p in files),
                  cohorts=dict(Counter(t.cohort for t in ordered)), total_bytes=manifest['total_bytes'],
                  present_files=sum(r['status'] == 'present_size_ok' for r in statuses),
                  missing_files=len(missing), missing_bytes=sum(r['size'] for r in missing),
                  wrong_size_files=sum(r['status'] == 'size_mismatch' for r in statuses),
                  pairs_fully_cached=sum(all(status_by_path[p] == 'present_size_ok'
                      for d in t.days for name in TASKS for p in sessions[t.pid, d].paths(name))
                      for t in ordered))
    if any(not r['path'].endswith('.bdf') for r in missing):
        raise ValueError('Missing small metadata or map in verified cache')
    missing_manifest = dict(repo_id=remote['repo_id'], revision=REVISION,
                            total_bytes=counts['missing_bytes'],
                            files=[{k: r[k] for k in ('path', 'size')} for r in missing])
    return manifest, missing_manifest, counts
