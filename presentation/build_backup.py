"""Render the optional jury backup slides separately from the recorded deck."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_deck import Deck, INK, TEAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    with TemporaryDirectory() as path:
        root = Path(path)
        d = Deck(root)
        for k, (title, first, left, second, right, note) in enumerate([
            ('Four-term CDRA', 'Population terms',
             'Video → theme → global shrinkage. Population physiology fits leave-person-out stimulus residuals.',
             'Personal terms', 'Ten previous-day residuals supply a shrunken rating offset and a centered ridge slope.',
             'Reserved population: stimulus 1.6516, ratings 1.6604, neural CDRA 1.6510 MAE.'),
            ('Two populations and two uncertainty families', 'Level 1 primary',
             '244 videos from 84 themes. Whole-theme bootstrap and joint MAE and R² bounds.',
             'Level 2 Phase 6', '61 participants and 2,416 later-day queries. Paired participant bootstrap.',
             'The historical reserved V1 and later reused development panels are reported separately.'),
            ('EmoEEG-MC selection diagnostic', 'Full reconstruction',
             '54 eligible participants; 48 DE / PSD, L1 / L2 and within- / cross-context conditions.',
             'Converged diagnostic', '12 participants, 72 folds per target. Target-selected C raised accuracy 13.14 and 7.66 pp.',
             'Publication tuning remains unresolved. Full-grid convergence and solver caveats remain.'),
            ('What the technical handoff covers', 'Local organizer sample',
             'Bounded rest quality control and a single aggregate output. No hosted scoring demonstrated.',
             'Research reproducibility', 'Pinned data and code, grouped splits, frozen estimates, aggregate outputs and checksums.',
             'Authorized data access is required for full replay. No restricted inputs are in the bundle.'),
        ], 1):
            d.start(k,'Jury backup',title,'Team 11','Reference only. Outside the recorded presentation.')
            d.inset(first,left,56,153,407,197)
            d.inset(second,right,497,153,407,197)
            d.callout(note)
            d.end()
        d.pdf.save()
        shutil.copyfile(root/'Team11_Presentation.pdf',a.out)


if __name__ == '__main__':
    main()
