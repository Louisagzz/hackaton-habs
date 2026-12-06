"""Replay the original sensory extractor and an 8-second sensitivity."""
import argparse
from pathlib import Path
import os

import video_features


class OpeningWindow:
    """Stop decoding after the presented frames while using the original formulas."""

    def __init__(self, source):
        self.source = source

    def __enter__(self):
        self.container = self.source.__enter__()
        return self

    def __exit__(self, *exc):
        return self.source.__exit__(*exc)

    @property
    def streams(self):
        return self.container.streams

    def decode(self, *args, **kwargs):
        for frame in self.container.decode(*args, **kwargs):
            if frame.time is not None and frame.time >= video_features.CLIP_S:
                break
            yield frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('media', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seconds', required=True, type=float, choices=(8., 10.25))
    parser.add_argument('--prefix-decode', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    if len(list(args.media.rglob('*.mp4'))) != 256:
        raise ValueError('Replay requires the verified 256 assets')
    video_features.CLIP_S = args.seconds
    if args.prefix_decode:
        original_open = video_features.av.open
        video_features.av.open = lambda *a, **k: OpeningWindow(original_open(*a, **k))
    table = video_features.video_table(args.media)
    table.to_csv(args.out, index=False)
    print(f'Processed {len(table)} files with a {args.seconds:g} s opening window')


if __name__ == '__main__':
    main()
