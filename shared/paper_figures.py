"""Draw the study design and an aggregate chart from the frozen session probe."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, TEAL, ORANGE = '#182B38', '#076C66', '#B44F2C'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = json.loads(args.probe.read_text())['means']
    values = [100 * data[k]['session'] for k in ('task', 'past_session_norm')]
    if [round(x, 2) for x in values] != [47.73, 3.93]:
        raise ValueError('Frozen session diagnostic differs')

    fig, ax = plt.subplots(figsize=(8, 2.85))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    ax.text(.5, .89, 'What does physiology add beyond the information already available?',
            ha='center', color=INK, fontsize=11, weight='bold')
    for x, color, title, labels in [
        (.027, TEAL, 'LEVEL 1  /  POPULATION PRETEST',
         ['Hold out video themes', 'Baseline: audiovisual features', 'Add: donor-panel physiology', 'Predict: mean arousal and valence']),
        (.515, '#365775', 'LEVEL 2  /  INDIVIDUAL CROSS-DAY',
         ['Hold out participants', 'Baseline: stimulus and prior ratings', 'Add: rest and evoked physiology', 'Predict: later-day arousal']),
    ]:
        ax.add_patch(FancyBboxPatch((x, .10), .457, .60, boxstyle='round,pad=.012',
                                    facecolor='#F5F7F6', edgecolor=color, linewidth=1.2))
        ax.annotate('', xy=(x+.23, .72), xytext=(.5, .84), arrowprops={'arrowstyle':'->','color':color})
        ax.text(x+.019, .60, title, color=color, fontsize=9.7, weight='bold')
        for i, line in enumerate(labels):
            ax.text(x+.019, .49-i*.096, line, color=INK, fontsize=9.4)
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    fig.savefig(args.out/'two_level_framework.pdf')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 2.25), layout='constrained')
    bars = ax.barh(['Task embedding', 'Past-session normalization'], values, color=[TEAL, ORANGE])
    ax.bar_label(bars, fmt='%.2f%%', padding=5, fontsize=9)
    ax.set_xlim(0, 58)
    ax.invert_yaxis()
    ax.set_xlabel('Same-session retrieval accuracy (%)')
    ax.grid(axis='x', alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(args.out/'session_retrieval_release.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
