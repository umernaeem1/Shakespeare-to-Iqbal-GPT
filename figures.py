"""Rebuild figures from the archived logs, notebook and text samples."""
import csv
import json
import re
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).parent
runs = {}
for file in sorted((root / 'results/logs').glob('*.csv')):
    with file.open(encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            name = r.get('run') or r['model'].replace('iqbal_', '').replace('_', '.')
            steps = int(r['iteration'])
            exposure = steps * int(r['block_size']) * int(r['batch_size']) / 1e6
            runs.setdefault(name, []).append((steps, float(r['train_loss']),
                                               float(r['val_loss']), exposure))

cells = json.loads((root / 'notebooks/journey.ipynb').read_text(encoding='utf-8'))['cells']
output = ''.join(cells[45]['outputs'][0]['text'])
english = [(int(i), float(t), float(v)) for i, t, v in
           re.findall(r'Iteration: (\d+)\nTrain: ([\d.]+)\nVal: ([\d.]+)', output)]
ink, teal, orange = '#152e46', '#007873', '#c4471c'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'text.color': ink, 'axes.labelcolor': ink,
                     'axes.titleweight': 'bold', 'axes.titlepad': 14, 'font.size': 11})

def save(fig, name):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e0e8ed')
        ax.tick_params(length=0, pad=7)
    fig.tight_layout(pad=1.5)
    fig.savefig(root / 'figures' / name, dpi=170)
    plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, title, rows in zip(axes, ['Shakespeare · 19D', 'Iqbal · v3'], [english, runs['v3']]):
    step, train, val = list(zip(*rows))[:3]
    best = min(rows, key=lambda r: r[2])
    ax.plot(step, train, color=teal, label='Training', lw=2.3)
    ax.plot(step, val, color=orange, label='Validation', lw=2.3)
    ax.axvline(best[0], color=ink, ls=':', lw=1)
    ax.scatter(*[best[0], best[2]], color=orange, zorder=3)
    ax.set_title(f'{title}   /   best at {best[0]:,}', loc='left')
    ax.set_xlabel('Optimizer updates')
    ax.set_ylabel('Loss (nats per character)')
    ax.legend(frameon=False)
save(fig, 'checkpoints.png')

fig, ax = plt.subplots(figsize=(10, 4.8))
for key, color in zip(['v1','v1.1','v2','v2.1','v3'], ['#875293','#da8d18',ink,teal,orange]):
    rows = runs[key]
    ax.plot([r[3] for r in rows], [r[2] for r in rows], label=key, color=color,
            lw=2, ls='--' if key in ['v1.1','v2.1'] else '-')
    best = min(rows, key=lambda r: r[2])
    ax.scatter(best[3], best[2], color=color, zorder=3)
ax.set_title('Iqbal   /   Each dot marks the lowest recorded validation loss', loc='left')
ax.set_xlabel('Millions of training characters processed, including repeated windows')
ax.set_ylabel('Validation loss (nats per character)')
ax.legend(ncol=5, frameon=False, loc='upper center')
save(fig,'exposure.png')

fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
for ax, prefix, label, options in zip(axes,['temp','topk','topp'],['Temperature','Top-k','Top-p'],
                                      [[0.3,0.5,0.7,1.0,1.2],[1,3,5,10,20],[0.5,0.7,0.8,0.9,0.95]]):
    values = []
    for option in options:
        file = root / 'results/decoding' / f'{prefix}_{option}_generated_text.txt'
        words = file.read_text(encoding='utf-8').split()
        pairs = list(zip(words, words[1:]))
        values.append(100*(1-len(set(pairs))/len(pairs)))
    bars = ax.bar(list(map(str, options)), values, color=teal)
    ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
    ax.set_title(label, loc='left')
    ax.set_ylim(0,100)
axes[0].set_ylabel('Repeated word pairs (%)')
save(fig, 'repetition.png')
