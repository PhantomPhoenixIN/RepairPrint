"""Publication plot of observed controlled changes; no population inference."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'results/master_20261221/13_robustness/semantic_witnesses_v1/full/summary.csv'
    rows = list(csv.DictReader(source.open()))
    languages = ['python', 'java', 'c', 'cpp']
    lookup = {(r['language'], r['transformation'], r['kind']): r for r in rows}
    panels = [
        ('preserving', 'Verified preservation over the declared finite input contract',
         ['identifier_rename', 'comment', 'formatting', 'parenthesization', 'unused_local', 'equivalent_loop', 'equivalent_condition'],
         ['Identifier', 'Comment', 'Formatting', 'Parentheses', 'Unused local', 'For/while', 'Conditional']),
        ('defect_inducing', 'Verified behavioral change within the same contract',
         ['literal', 'operator', 'operand_exchange', 'argument_exchange', 'variable', 'initialization', 'boundary', 'return_value', 'type', 'data_flow', 'control_flow', 'argument_selection'],
         ['Literal', 'Operator', 'Operands', 'Arguments', 'Variable', 'Init.', 'Boundary', 'Return', 'Type', 'Data flow', 'Control', 'Arg. select.'])]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 1, figsize=(7.3, 4.9), gridspec_kw={'height_ratios': [1, 1]})
    for axis, (kind, title, transformations, labels) in zip(axes, panels):
        matrix = np.empty((4, len(transformations)))
        for i, language in enumerate(languages):
            for j, transformation in enumerate(transformations):
                row = lookup[language, transformation, kind]
                if int(row['verified']) != int(row['variants']):
                    raise RuntimeError('Unverified transformation in publication plot')
                matrix[i, j] = int(row['changed']) / int(row['verified'])
        image = axis.imshow(matrix, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        for i, language in enumerate(languages):
            for j, transformation in enumerate(transformations):
                row = lookup[language, transformation, kind]
                axis.text(j, i, f"{row['changed']}/{row['verified']}", ha='center', va='center',
                          fontsize=7, color='white' if matrix[i, j] > .5 else '#172c43')
        axis.set_xticks(range(len(labels)), labels, rotation=32, ha='right', rotation_mode='anchor')
        axis.set_yticks(range(4), ['Python', 'Java', 'C', 'C++'])
        axis.set_title(title, loc='left', fontsize=9, pad=8)
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=.075, right=.91, top=.94, bottom=.16, hspace=.85)
    color = fig.colorbar(image, cax=fig.add_axes([.935, .29, .017, .47]), ticks=[0, 1])
    color.ax.set_ylabel('Fraction of vectors that change', rotation=90, labelpad=5)
    fig.text(.075, .015, 'Cells: changed / verified variants. Synthetic templates and language counterparts are correlated.\nCandidate v4; exhaustive 49-input contract. These fractions do not estimate real-defect prevalence.', fontsize=7)
    folder = ROOT / 'paper/figures'
    folder.mkdir(exist_ok=True)
    for suffix in ['pdf', 'png', 'svg']:
        fig.savefig(folder / f'controlled_witness_changes.{suffix}', dpi=300)
    svg=folder/'controlled_witness_changes.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__ == '__main__':
    main()
