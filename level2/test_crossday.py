"""Regression checks for exposure history and chronological calibration."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from crossday_design import Session, build_tasks, novel_queries, order_population
from crossday_linear import calibrated, evaluate, PRIMARY_ALPHA
from habs_crossday_baseline import measure
from signals import temporal_logpowers


class ExposureTests(unittest.TestCase):
    def test_unmatched_unrated_and_metadata_only_exposures_prevent_novelty(self):
        history = pd.DataFrame([
            (1, 1, 'earlier-unmatched', np.nan, np.nan, -1),
            (2, 2, 'earlier-unrated', 20, np.nan, -1),
            (3, 2, 'earlier-unmatched', 30, 100, 10),
            (4, 2, 'earlier-unrated', 31, 115, 11),
            (5, 2, 'metadata-only-history', 32, 130, 12),
            (6, 2, 'genuine-first', 33, 145, 13),
            (7, 2, 'genuine-first', 34, 160, 14),
        ], columns=['row_id', 'day', 'video', 'video_presentation_order', 'meta_onset', 'metadata_event'])
        sessions = {
            ('id', 1): Session('p', 'a', {}, [(0, 1, 'metadata-only-history', 80, 10)]),
            ('id', 2): Session('p', 'b', {}, [(13, 4, 'genuine-first', 145, 10),
                                                   (14, 5, 'genuine-first', 160, 10)]),
        }
        later = history.iloc[2:]
        kept = novel_queries(history, later, 2, sessions, 'id')
        self.assertEqual(kept.row_id.tolist(), [6])

    def test_ambiguous_order_excludes_whole_session_for_calibration(self):
        rows = pd.DataFrame(dict(participant_id=['id'] * 2, day=[1, 1], scorable=[True, True],
                                 window_in_segment=[True, True], join_reason=['matched_full'] * 2,
                                 meta_onset=[15., 15.], video_presentation_order=[1, 2],
                                 order_exclusion=['', ''], order=[np.nan, np.nan], order_source=['', '']))
        self.assertTrue(order_population(rows, matched=True).order.isna().all())

    def test_common_queries_follow_calibration_and_heldout_videos_never_calibrate(self):
        n = 32
        frame = pd.DataFrame(dict(row_id=range(n), participant_id=['id'] * n, cohort=['1'] * n,
                                  day=[1] * 12 + [2] * 20, video=[str(i) for i in range(n)],
                                  order=list(range(12)) + list(range(20)), meta_onset=np.nan,
                                  video_presentation_order=list(range(12)) + list(range(20)),
                                  metadata_event=-1))
        heldout = {str(i) for i in [0, 12, 22, 25, 26, 27, 28, 29, 30, 31]}
        (task,), _, _ = build_tasks(frame, frame, {}, (0, 5, 10), 5, heldout)
        self.assertEqual(task.budget, 10)
        self.assertGreaterEqual(len(task.query), 5)
        self.assertTrue(task.query.order.min() > task.fresh.order.max())
        self.assertTrue(set(task.query.video) <= heldout)
        self.assertFalse(set(task.earlier.video) & heldout)
        self.assertFalse(set(task.fresh.video) & heldout)


def paired_fixture():
    rng = np.random.default_rng(51)
    records = []
    for pid in range(4):
        for day in (1, 2):
            for trial in range(18):
                x = rng.normal()
                records.append((f'p{pid}', str(pid % 3 + 1), day, trial, f'{day}-{trial}',
                                'theme', float(np.clip(5 + x + .25 * pid, 1, 9)), x))
    frame = pd.DataFrame(records, columns=['participant_id', 'cohort', 'day', 'order', 'video',
                                          'video_theme', 'rating_arousal', 'x']).reset_index(names='row_id')
    return frame.assign(meta_onset=frame.order, metadata_event=-1, video_presentation_order=frame.order)


class LinearTests(unittest.TestCase):
    def test_centered_ridge_and_zero_shot(self):
        features = pd.DataFrame({'x': [-1., 1., 2.]})
        targets = pd.DataFrame({'rating_arousal': [4., 6.]})
        query = features.iloc[[2]]
        pop = pd.Series([0., 0., 0.])
        self.assertAlmostEqual(calibrated(targets, query, np.full(2, 5.), features, pop)[0],
                               4 / (2 + PRIMARY_ALPHA))
        np.testing.assert_array_equal(calibrated(targets.iloc[:0], query, [], features, pop), [0.])

    def test_matched_rows_and_optional_gsr_fallback(self):
        frame = paired_fixture()
        k = (0, 5, 10)
        tasks, _, _ = build_tasks(frame, frame, {}, k, 5)
        x = frame[['x']]
        result = evaluate(frame, tasks, [x, x], k, (pd.Index([], dtype=int), x.iloc[:0]))
        self.assertEqual((result['status'], result['queries']), ('executed', 32))
        for dose in map(str, k):
            by_model = {r['model']: r for r in result['results'][dose]}
            self.assertEqual({r['queries'] for r in by_model.values()}, {32})
            self.assertEqual(len(result['alignment'][dose]['misaligned_draws_macro_mae']), 200)
            self.assertEqual(by_model['prior_adapted_restnorm']['participant_macro_mae'],
                             by_model['prior_adapted_restnorm_gsr_fallback']['participant_macro_mae'])
        self.assertEqual(result['paired']['0']['same_day_vs_prior_restnorm']['delta_macro_mae'], 0)

    def test_query_targets_do_not_change_predictions_for_their_fold(self):
        frame = paired_fixture()
        k = (0, 5, 10)

        def capture(data):
            tasks, _, _ = build_tasks(data, data, {}, k, 5)
            with patch('crossday_linear.measure', wraps=measure) as score:
                evaluate(data, tasks, [data[['x']], data[['x']]], k)
                # 12 recipes and the identical aligned score per dose in the first ID fold.
                calls = score.call_args_list[:13 * len(k)]
                return np.array([call.args[1] for call in calls])

        first, _, _ = build_tasks(frame, frame, {}, k, 5)
        changed = frame.copy()
        changed.loc[first[0].query.index, 'rating_arousal'] = 1.
        np.testing.assert_array_equal(capture(frame), capture(changed))

    def test_temporal_eeg_frames_preserve_frequency_and_duration(self):
        fs = 1000
        t = np.arange(8 * fs) / fs
        power = temporal_logpowers(np.sin(2 * np.pi * 10 * t), fs)
        self.assertEqual(power['alpha'].shape, (8,))
        self.assertTrue(np.all(power['alpha'] > power['beta']))


if __name__ == '__main__':
    unittest.main()
