"""Organizer entry point for bounded checks on the HABS pre-video rest window."""
import json
from pathlib import Path
import sys

DEVELOPMENT = Path(__file__).resolve().parent / 'scripts' / 'development'
sys.path.insert(0, str(DEVELOPMENT))
from crossday_portable import rest_session_checks


def process(data_dir: Path, out_dir: Path) -> None:
    """Check up to three local rest sessions and write aggregate QC counts."""
    data, out = Path(data_dir).resolve(), Path(out_dir).resolve()
    if not data.is_dir() or out.is_relative_to(data) or data.is_relative_to(out):
        raise ValueError('Use an existing dataset root and a separate output directory')
    sessions = rest_session_checks(data, limit=3)
    result = {
        'mode': 'pre_video_rest_quality_check',
        'sessions_checked': len(sessions),
        'eeg_channels_usable_min': min(row['eeg_channels'] for row in sessions),
        'eeg_channels_usable_max': max(row['eeg_channels'] for row in sessions),
        'sessions_with_usable_modality': {
            modality: sum(bool(row['modalities'].get(modality)) for row in sessions)
            for modality in ('eeg', 'gsr', 'resp')
        },
        'model_fitted': False,
        'arousal_predictions_written': False,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'rest_quality.json').write_text(json.dumps(result, indent=2) + '\n')
