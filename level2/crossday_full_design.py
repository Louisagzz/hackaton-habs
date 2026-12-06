"""Freeze full-scale paired acquisition using identity and rating-availability flags."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from crossday_design import (KEY, PRIVATE, ROOT, TASKS, build_tasks, join_ledger, load_inventory,
                             novel_queries, order_population, save_private, temporal_rows)

ROLES = ('train', 'validation', 'test')
DOSES = (0, 5, 10, 20)
DATA = ROOT / 'data'
LABELS = DATA / 'labels_train.csv'
SPLITS = ROOT / 'reports/eda/splits_internal/participant.csv'
LEDGER = ROOT / 'reports/eda/annotation_event_joins_internal.csv'
MISSING = PRIVATE / 'full_missing_bdfs_internal.json'
MANIFEST = PRIVATE / 'full_waveform_manifest_internal.json'
SUMMARY = PRIVATE / 'full_feasibility_internal.json'


def sha256(path):
    with path.open('rb') as reader:
        return hashlib.file_digest(reader, 'sha256').hexdigest()


def frozen_covariates(labels=LABELS, splits=SPLITS):
    columns = [*KEY, 'cohort', 'video_theme', 'video_presentation_order']
    raw = pd.read_csv(labels, usecols=columns, dtype='string').reset_index(names='row_id')
    assign = pd.read_csv(splits, usecols=['row_id', *KEY, 'split'], dtype='string')
    assign['row_id'] = assign.row_id.astype(int)
    assign = assign.set_index('row_id').sort_index()
    for frame in (raw, assign):
        for field in ('day', 'start_marker', 'end_marker'):
            frame[field] = pd.to_numeric(frame[field], errors='raise').astype(float)
    if not raw.set_index('row_id')[KEY].equals(assign[KEY]):
        raise ValueError('Frozen split identity differs from source annotations')
    selected = assign[assign.split.isin(ROLES)]
    groups = selected.groupby('participant_id').split
    if groups.nunique().gt(1).any():
        raise ValueError('Participant crosses frozen partitions')
    if not assign.split.isin([*ROLES, 'excluded']).all():
        raise ValueError('Unexpected frozen partition')
    raw['row_split'] = raw.row_id.map(assign.split)
    raw['participant_split'] = raw.participant_id.map(groups.first())
    raw['video_presentation_order'] = pd.to_numeric(raw.video_presentation_order, errors='coerce').astype(float)
    return raw


def task_panel(task, name):
    return dict(name=name, earlier_calibration_row_ids=task.earlier.row_id.tolist(),
                same_day_calibration_row_ids=task.fresh.row_id.tolist(),
                query_row_ids=task.query.row_id.tolist(), supported_doses=[k for k in DOSES if k <= task.budget])


def third_day(history, frame, sessions, pid):
    days = [frame.loc[frame.day.eq(d) & frame.order.notna()].sort_values('order') for d in (1, 2, 3)]
    if any(len(day) < 5 for day in days) or not all(
            (pid, d) in sessions and sessions[pid, d].rest_prevideo for d in (1, 2, 3)):
        return None
    first, second, third = days
    query = novel_queries(history, third, 3, sessions, pid)
    if len(query) < 5:
        return None
    cutoff = query.iloc[-5].order
    prefix = third.loc[third.order.lt(cutoff)].iloc[:min(20, len(first))]
    if len(prefix) < 5:
        return None
    query = query.loc[query.order.gt(prefix.order.iloc[-1])]
    # At each k, pool k//2 Day 1 and ceil(k/2) Day 2 labels to
    # match the total Day 1-only and same-day budgets.
    supported = [k for k in DOSES if k <= min(len(first), len(prefix)) and (k + 1) // 2 <= len(second)]
    return dict(name='day3', query_row_ids=query.row_id.tolist(), supported_doses=supported,
                day1_calibration_row_ids=first.iloc[:20].row_id.tolist(),
                day2_calibration_row_ids=second.iloc[:10].row_id.tolist(),
                same_day_calibration_row_ids=prefix.row_id.tolist())


def build():
    rows = frozen_covariates()
    role_sizes = rows.groupby('participant_split').participant_id.nunique().to_dict()
    rows = rows[rows.participant_split.notna()].copy().reset_index(drop=True)
    flags = pd.read_csv(LEDGER, usecols=['row_id', 'rating_pair', 'sentinel_row', 'rating_tool']).set_index('row_id')
    rows['join_reason'] = join_ledger(rows, LEDGER, LABELS)
    rows['scorable'] = (rows.row_split.eq(rows.participant_split) &
                        rows.row_id.map(flags.rating_pair).eq(True) &
                        ~rows.row_id.map(flags.sentinel_row).eq(True) &
                        rows.video.notna() & rows.video_theme.notna() & rows.day.notna())
    remote, sessions, counts = load_inventory(DATA)
    checks = json.loads((PRIVATE / 'full_remote_bdf_integrity_internal.json').read_text())
    if checks['revision'] != remote['revision']:
        raise ValueError('Stale Hub integrity inventory')
    checks = checks['records']
    rows, audit = temporal_rows(rows, sessions, DATA, remote)
    population = order_population(rows, matched=True)
    sizes = {item['path']: item['size'] for item in remote['files']}
    participants, pairs = [], []
    summary = dict(inventory=counts, chronology=audit, release=remote['revision'],
                   frozen_participant_counts=role_sizes, roles={})
    file_roles = {}
    for role in ROLES:
        history = rows[rows.participant_split.eq(role)]
        pop = population[population.participant_split.eq(role)]
        tasks, _, _ = build_tasks(pop, history, sessions, (0, 5, 10), 5)
        extended, _, _ = build_tasks(pop, history, sessions, DOSES, 5)
        extended = {t.pid: t for t in extended if t.budget >= 20}
        assigned = summary['roles'][role] = dict(ids=0, base_sessions=0, day3_sessions=0,
                                                  candidates_earlier=0, candidates_later=0,
                                                  queries_k10=0, ids_k20=0, queries_k20=0,
                                                  third_ids_by_dose=Counter(), cohorts=Counter(), day2_run=Counter())
        for t in tasks:
            if t.budget < 10 or not all(sessions[t.pid, d].rest_prevideo for d in t.days):
                continue
            pair_days = list(t.days)
            panels = [task_panel(t, 'first_two_days_k10')]
            assigned['ids'] += 1
            assigned['base_sessions'] += 2
            assigned['candidates_earlier'] += t.eligible_trials[0]
            assigned['candidates_later'] += t.eligible_trials[1]
            assigned['queries_k10'] += len(t.query)
            assigned['cohorts'][t.cohort] += 1
            assigned['day2_run']['-'.join(map(str, t.days))] += 1
            if t.pid in extended:
                panels.append(task_panel(extended[t.pid], 'first_two_days_k20'))
                assigned['ids_k20'] += 1
                assigned['queries_k20'] += len(extended[t.pid].query)
            if t.days == (1, 2):
                extra = third_day(history[history.participant_id.eq(t.pid)],
                                  pop[pop.participant_id.eq(t.pid)], sessions, t.pid)
                if extra:
                    pair_days.append(3)
                    panels.append(extra)
                    assigned['day3_sessions'] += 1
                    assigned['third_ids_by_dose'].update(map(str, extra['supported_doses']))
            pairs.append(dict(participant_id=t.pid, cohort=t.cohort, split=role, days=pair_days, panels=panels))
            for day in pair_days:
                level = 'third' if len(pair_days) == 3 and day == pair_days[-1] else 'base'
                session = sessions[t.pid, day]
                participants.append(dict(participant_id=t.pid, cohort=t.cohort, split=role, day=day,
                                         protocol=session.protocol, metadata_path=session.metadata))
                paths = {session.metadata}
                for task in TASKS:
                    paths.update(session.paths(task))
                for path in paths:
                    if path in file_roles:
                        raise ValueError('Unexpected duplicated path across recordings')
                    file_roles[path] = (role, level)
    if summary['roles']['train']['ids'] != 87:
        raise ValueError('Training eligibility differs from the preserved 87-ID result')

    all_files, pending = [], []
    for path in sorted(file_roles):
        item = dict(path=path, size=sizes[path])
        local = DATA / path
        role, level = file_roles[path]
        group = summary['roles'][role].setdefault(level, Counter())
        if path.endswith('.bdf'):
            proof = checks[path]
            if proof['size'] != item['size'] or not proof['sha256']:
                raise ValueError('Hub digest inventory mismatch')
            item['sha256'] = proof['sha256']
            group.update({'required_bdfs': 1, 'required_bytes': item['size']})
            if local.exists():
                if local.stat().st_size != item['size'] or sha256(local) != item['sha256']:
                    raise ValueError('Cached BDF failed exact pinned integrity')
                group['verified_cached_bdfs'] += 1
            else:
                pending.append(item)
                group.update({'missing_bdfs': 1, 'missing_bytes': item['size']})
        all_files.append(item)
    if set(x['path'] for x in pending) != {p for p in file_roles if not (DATA / p).exists()}:
        raise ValueError('Unexpected missing non-waveform input')
    common = dict(repo_id=remote['repo_id'], revision=remote['revision'])
    save_private(MANIFEST, dict(common, full_scale=True, frozen_split_sha256=sha256(SPLITS),
                                participants=participants, pairs=pairs,
                                files=all_files, total_bytes=sum(x['size'] for x in all_files)))
    save_private(MISSING, dict(common, files=pending, total_bytes=sum(x['size'] for x in pending)))
    summary.update(missing_files=len(pending), missing_bytes=sum(x['size'] for x in pending),
                   extraction_manifest_sha256=sha256(MANIFEST), missing_manifest_sha256=sha256(MISSING),
                   total_sessions=len(participants), reserved_outcome_values_loaded=False)
    save_private(SUMMARY, summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    os.umask(0o077)
    build()
