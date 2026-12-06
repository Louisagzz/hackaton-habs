import unittest
import pandas as pd

from splits import generate, validate


class SplitTests(unittest.TestCase):
    def frame(self):
        rows = []
        for p in range(30):
            for v in range(30):
                rows.append(dict(participant_id=f"S{p}", video=f"V{v}", day=1, start_marker=v*2, end_marker=v*2+1))
        return pd.DataFrame(rows)

    def test_all_schemes_have_no_prohibited_overlap(self):
        frame = self.frame()
        for scheme in ("participant", "video", "joint"):
            assignment = generate(frame, scheme)
            self.assertFalse(any(validate(frame, assignment, scheme).values()))
            self.assertTrue({"train", "validation", "test"} <= set(assignment.split))

    def test_label_changes_and_row_order_do_not_change_assignments(self):
        frame = self.frame()
        first = generate(frame, "joint").set_index("row_id").split.sort_index()
        frame["final_emotion_label"] = "arbitrary"
        second = generate(frame.sample(frac=1, random_state=2), "joint").set_index("row_id").split.sort_index()
        pd.testing.assert_series_equal(first, second)

    def test_missing_and_duplicate_keys_are_excluded(self):
        frame = self.frame()
        frame.loc[0, "day"] = None
        frame = pd.concat([frame, frame.iloc[[1]]], ignore_index=True)
        result = generate(frame, "participant")
        self.assertEqual(result.reason.eq("incomplete_trial_key").sum(), 1)
        self.assertEqual(result.reason.eq("duplicate_trial_key").sum(), 2)

    def test_injected_leakage_is_detected(self):
        frame = self.frame()
        result = generate(frame, "participant")
        result.loc[0, "split"] = "validation" if result.loc[0, "split"] != "validation" else "test"
        with self.assertRaises(AssertionError):
            validate(frame, result, "participant")


if __name__ == "__main__":
    unittest.main()
