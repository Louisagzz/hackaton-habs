"""Time local Phase 3 extraction on three cached frozen-training sessions."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import pandas as pd

from crossday_design import PRIVATE, ROOT, load_inventory, save_private
from crossday_extract import SPLITS, extract_cached, plan

WORKERS = 2


def counters():
    return {k: int(v) for k, v in (line.split(':') for line in Path('/proc/self/io').read_text().splitlines())}


def timed(source, selection, paths, manifest, ends, cache, code_sha):
    before, start = counters(), perf_counter()
    events_path = extract_cached(source, selection, paths, manifest, ends, cache, code_sha)
    elapsed, after = perf_counter() - start, counters()
    result = pd.read_csv(events_path, usecols=['window_valid'])
    return dict(cohort=selection['cohort'], seconds=elapsed, events=len(result),
                valid_windows=int(result.window_valid.sum()), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                input_bdf_bytes=sum((source / p).stat().st_size for p in paths if p.endswith('.bdf')),
                logical_read_bytes=after['rchar'] - before['rchar'],
                physical_read_bytes=after['read_bytes'] - before['read_bytes'])


def run():
    os.umask(0o077)
    source = (ROOT / 'data').resolve()
    labels = source / 'labels_train.csv'
    remote, sessions, _ = load_inventory(source)
    sizes = {r['path']: r['size'] for r in remote['files']}
    benchmark = PRIVATE / 'benchmark'
    benchmark.mkdir(exist_ok=True, mode=0o700)
    marker = pd.read_csv(source / 'markers.csv')
    ends = marker.set_index('Start Marker')['End Marker'].to_dict()
    pilot = pd.read_csv(ROOT / 'reports/phase3/trial_features_internal.csv',
                        usecols=['participant_id', 'day', 'cohort', 'split_participant'])
    scope = (pilot.loc[pilot.split_participant.eq('train') & pilot.cohort.isin([1, 2, 3])]
             .sort_values(['cohort', 'participant_id', 'day']).drop_duplicates('cohort'))
    work, names = [], set()
    for row in scope.itertuples():
        sess = sessions[row.participant_id, row.day]
        items = [sess.metadata, *sess.paths('emotion-video'), *sess.paths('resting-state')]
        names.update(items)
        work.append((dict(participant_id=row.participant_id, day=int(row.day), cohort=str(row.cohort),
                          metadata_path=sess.metadata), items))
    if len(work) != 3:
        raise ValueError('Expected three prior approved cached sessions in eligible cohorts')
    manifest = dict(repo_id=remote['repo_id'], revision=remote['revision'],
                    files=[dict(path=p, size=sizes[p]) for p in sorted(names)],
                    total_bytes=sum(sizes[p] for p in names))
    # A unique benchmark cache key ensures the timing is of extraction, including BDF reads.
    code_sha = ['local-benchmark', str(os.getpid()), str(perf_counter())]
    observations = []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        queue = [pool.submit(timed, source, selection, items, manifest, ends, benchmark, code_sha)
                 for selection, items in work]
        for future in as_completed(queue):
            observations.append(future.result())
            elapsed = perf_counter() - start
            result = dict(workers=WORKERS, temporal_eeg=True, benchmark_sessions=3, completed=len(observations),
                          remaining=3-len(observations), elapsed_seconds=elapsed, observations=observations)
            save_private(PRIVATE / 'benchmark_temporal_internal.json', result)
    total = perf_counter() - start
    stats = plan(json.loads((PRIVATE / 'waveform_manifest_internal.json').read_text()), source, labels, SPLITS)[1]
    result.update(elapsed_seconds=total, sessions_per_minute=len(observations) / total * 60,
                  logical_read_mb_per_second=sum(x['logical_read_bytes'] for x in observations) / total / 1e6,
                  physical_read_mb_per_second=sum(x['physical_read_bytes'] for x in observations) / total / 1e6,
                  extraction_only_estimate_seconds=60 * total / len(observations),
                  acquisition_estimate_seconds=None, paired_sessions_remaining=2 * stats['total_pairs'],
                  acquisition_blocked=True)
    save_private(PRIVATE / 'benchmark_temporal_internal.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
