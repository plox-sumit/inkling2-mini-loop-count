"""Tweet-sized PNG charts. Reads paper/stats.json and analysis/full1+explore1/graded.csv, writes writeup/tweet_*.png.

usage (project root):  python writeup/tweet_charts.py   (run paper/make_figures.py first)
"""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'writeup'
S = json.load(open(ROOT / 'paper/stats.json'))
BLUE, ORANGE, AQUA, YELLOW, GREY = '#257de0', '#f47230', '#00b894', '#f2a600', '#c4c4c4'
INK, INK2 = '#191919', '#5e5e5e'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Segoe UI', 'DejaVu Sans'], 'font.size': 17,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
                     'axes.edgecolor': '#999999', 'xtick.color': INK, 'ytick.color': INK2, 'axes.grid': True,
                     'axes.grid.axis': 'y', 'grid.color': '#e6e6e6', 'axes.axisbelow': True, 'legend.frameon': False})
KEYS = ['1v', '2', '3', '4', '5']
LOOPS = ['1 loop*', '2 loops', '3 loops\n(trained)', '4 loops', '5 loops']
acc = lambda k, e='low': 100 * S['accuracy'][f'{k}/{e}']['k'] / S['accuracy'][f'{k}/{e}']['n']


def chart(title, sub, foot, h=6.75):
    fig, ax = plt.subplots(figsize=(12, h), dpi=150)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.2)
    fig.text(0.07, 1 - 0.5 / h, title, fontsize=26, weight='bold', color=INK)
    fig.text(0.07, 1 - 0.9 / h, sub, fontsize=16, color=INK2)
    fig.text(0.97, 1 - 0.5 / h, '@plox_sumit', fontsize=14, color=INK2, ha='right')
    fig.text(0.07, 0.2 / h, foot, fontsize=12.5, color=INK2)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', facecolor='white')
    plt.close(fig)


# 1. hero: accuracy and speed per loop count
fig, ax = chart('Change the loop count, lose the brain',
                'Inkling 2 Mini, math problems solved (%) at each loop count. Speed below each bar.',
                'n = 200 problems for 2 and 3 loops, 50 for 1, 4, 5 · low thinking effort · 3-bit GGUF, llama.cpp, Tesla T4 · *1 loop needs an extra flag to load')
ys = [acc(k) for k in KEYS]
ax.bar(range(5), ys, width=0.62, color=[BLUE if k == '3' else GREY for k in KEYS])
for i, (k, y) in enumerate(zip(KEYS, ys)):
    ax.text(i, y + 2, f'{y:.0f}%', ha='center', fontsize=22, weight='bold', color=INK)
sp = S['speed_q3']
ax.set_xticks(range(5), [f"{l}\n{sp[k]:.0f} tok/s ({sp[k] / sp['3']:.2f}×)" for k, l in zip(KEYS, LOOPS)], fontsize=15)
ax.set_ylim(0, 108); ax.set_yticks([0, 25, 50, 75, 100], ['0', '25', '50', '75', '100%'])
ax.tick_params(length=0)
save(fig, 'tweet_1_accuracy')

# 2. how each answer ended (low effort)
cats = [('correct', BLUE), ('wrong number', ORANGE), ('no clean final answer', AQUA), ('ran until the 2,048-token cap', YELLOW)]
fig, ax = chart('Broken loops don\'t answer wrong. They never finish.',
                'How each answer ended, low effort (% of answers)',
                'Strict grading: an answer cut off at the token cap counts as wrong · same runs as the previous chart')
names = ['1 pass*, low', '2 passes, low', '3 passes, low', '4 passes, low', '5 passes, low']
ax.grid(False); ax.set_yticks([])
for i, n in enumerate(names):
    left = 0
    for (c, col), w in zip(cats, S['outcomes'][n]):
        if w:
            ax.barh(4 - i, max(w - 0.5, 0.3), left=left + 0.25, height=0.66, color=col, lw=0)
            if w >= 7:
                ax.text(left + w / 2, 4 - i, f'{w:.0f}', ha='center', va='center', fontsize=15,
                        color='white' if col == BLUE else INK, weight='bold')
        left += w
    ax.text(-1.5, 4 - i, LOOPS[i].replace('\n', ' '), ha='right', va='center', fontsize=16, color=INK)
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100], ['0', '25', '50', '75', '100%'])
ax.spines['bottom'].set_visible(False); ax.tick_params(length=0)
fig.subplots_adjust(left=0.2, bottom=0.25)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in cats], labels=[c for c, _ in cats], ncol=4,
          loc='upper center', bbox_to_anchor=(0.42, -0.07), fontsize=13.5, handlelength=1, columnspacing=1.2)
save(fig, 'tweet_2_outcomes')

# 3. time per correct answer: faster tokens, far slower answers
G = list(csv.DictReader(open(ROOT / 'analysis/full1+explore1/graded.csv', encoding='utf-8')))
spc = {}
for k in ('3', '2'):
    g = [r for r in G if r['setting'] == k and r['effort'] == 'low']
    spc[k] = sum(float(r['gen_seconds']) for r in g) / sum(r['correct'] == 'True' for r in g)
fig, ax = chart(f"{spc['2'] / spc['3']:.0f}× slower where it counts",
                'Seconds of generation per correct answer (low effort, 200 problems, Tesla T4)',
                'Measured generation time ÷ number of correct answers · 2 loops makes tokens 1.36× faster but almost none of them lead anywhere', h=5.4)
ax.grid(axis='x'); ax.grid(axis='y', visible=False)
ax.barh([1, 0], [spc['3'], spc['2']], height=0.55, color=[BLUE, GREY])
for y, k in ((1, '3'), (0, '2')):
    ax.text(spc[k] + 10, y, f'{spc[k]:.0f} s', va='center', fontsize=22, weight='bold', color=INK)
ax.set_yticks([1, 0], ['3 loops (trained)', '2 loops'], fontsize=16, color=INK)
ax.set_xlim(0, max(spc.values()) * 1.15); ax.tick_params(length=0)
fig.subplots_adjust(left=0.2, top=0.74, bottom=0.22)
save(fig, 'tweet_3_time_per_correct')

# 4. replication with a 4-bit build
Q4 = list(csv.DictReader(open(ROOT / 'analysis/q4full1/graded.csv', encoding='utf-8')))
q4 = {k: 100 * sum(r['correct'] == 'True' for r in Q4 if r['setting'] == k) / sum(r['setting'] == k for r in Q4) for k in ('3', '2')}
fig, ax = chart('Not a quantisation artefact',
                'Problems solved (%), low effort, same 200 problems, two different builds',
                '3-bit unsloth UD-Q3_K_XL on a T4 · 4-bit ggml-org IQ4_NL on A10-class GPUs · same llama.cpp build, prompts and seeds')
x = [0, 1]
for dx, col, lab, vals in ((-0.18, BLUE, '3-bit build', [acc('3'), acc('2')]), (0.18, ORANGE, '4-bit build', [q4['3'], q4['2']])):
    ax.bar([i + dx for i in x], vals, width=0.34, color=col, label=lab)
    for i, v in zip(x, vals):
        ax.text(i + dx, v + 2, f'{v:.0f}%', ha='center', fontsize=22, weight='bold', color=INK)
ax.set_xticks(x, ['3 loops (trained)', '2 loops'], fontsize=16)
ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100], ['0', '25', '50', '75', '100%']); ax.tick_params(length=0)
ax.legend(loc='upper right', fontsize=15)
save(fig, 'tweet_4_replication')

# 5. one-image summary: the four results above as a 2x2 grid
plt.rcParams.update({'font.size': 15})
fig = plt.figure(figsize=(16, 10), dpi=150)
gs = fig.add_gridspec(2, 2, left=0.055, right=0.975, top=0.755, bottom=0.11, hspace=0.75, wspace=0.17)
fig.text(0.055, 0.935, 'Inkling 2 Mini: the loop count is not a free speed dial', fontsize=31, weight='bold', color=INK)
fig.text(0.055, 0.885, 'The model was trained to run its middle 12 layers 3 times per token. llama.cpp lets you change that at load time. Here is what it costs.',
         fontsize=16, color=INK2)
fig.text(0.975, 0.935, '@plox_sumit', fontsize=16, color=INK2, ha='right')
fig.text(0.055, 0.025, '3-bit GGUF (unsloth UD-Q3_K_XL), llama.cpp, Tesla T4 · low thinking effort · n = 200 GSM8K + MATH problems for 2 and 3 loops, 50 for 1, 4, 5 · '
         '*1 loop needs an extra flag to load', fontsize=12, color=INK2)
pct = lambda ax: (ax.set_ylim(0, 115), ax.set_yticks([0, 50, 100], ['0', '50', '100%']))


def panel(pos, letter, title, sub):
    ax = fig.add_subplot(pos)
    ax.text(0, 1.25, f'{letter}  {title}', transform=ax.transAxes, fontsize=19, weight='bold', color=INK)
    ax.text(0, 1.11, sub, transform=ax.transAxes, fontsize=14, color=INK2)
    ax.tick_params(length=0)
    return ax


short = ['1*', '2', '3\ntrained', '4', '5']
ax = panel(gs[0, 0], 'A', 'Accuracy falls off a cliff on both sides of 3', 'Math problems solved (%)')
ax.bar(range(5), ys, width=0.6, color=[BLUE if k == '3' else GREY for k in KEYS])
for i, y in enumerate(ys):
    ax.text(i, y + 3, f'{y:.0f}%', ha='center', fontsize=18, weight='bold', color=INK)
ax.set_xticks(range(5), short); ax.set_xlabel('loops per token', color=INK2); pct(ax)

ax = panel(gs[0, 1], 'B', 'Speed does exactly what the arithmetic predicts', 'Tokens per second. Dashed: prediction from layer passes (12 + 12 × loops)')
xs = [1, 2, 3, 4, 5]
pred = [sp['3'] * 48 / (12 + 12 * n) for n in xs]
ax.plot(xs, pred, color='#9a9a9a', ls='--', lw=2, zorder=1)
ax.scatter(xs, [sp[k] for k in KEYS], s=130, color=[BLUE if k == '3' else '#8c8c8c' for k in KEYS], zorder=3, edgecolor='white', lw=1.5)
for n, k in zip(xs, KEYS):
    ax.text(n + 0.13, sp[k] + 2.5, f"{sp[k] / sp['3']:.2f}×", fontsize=15, color=INK, weight='bold')
ax.set_xticks(xs, short); ax.set_xlabel('loops per token', color=INK2); ax.set_xlim(0.6, 5.6); ax.set_ylim(0, 68)

ax = panel(gs[1, 0], 'C', 'Broken loops don\'t answer wrong. They never finish.',
           f"How each answer ended (%) · per correct answer: {spc['2']:.0f}s at 2 loops vs {spc['3']:.0f}s at 3 ({spc['2'] / spc['3']:.0f}×)")
ax.grid(False); ax.set_yticks([])
for i, n in enumerate(names):
    left = 0
    for (c, col), w in zip(cats, S['outcomes'][n]):
        if w:
            ax.barh(4 - i, max(w - 0.6, 0.3), left=left + 0.3, height=0.7, color=col, lw=0)
            if w >= 9:
                ax.text(left + w / 2, 4 - i, f'{w:.0f}', ha='center', va='center', fontsize=13,
                        color='white' if col == BLUE else INK, weight='bold')
        left += w
    ax.text(-1.5, 4 - i, ['1 loop*', '2 loops', '3 loops', '4 loops', '5 loops'][i], ha='right', va='center', fontsize=14, color=INK)
ax.set_xlim(0, 100); ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in cats],
          labels=['correct', 'wrong number', 'no clean answer', 'hit the 2,048-token cap'], ncol=4,
          loc='upper center', bbox_to_anchor=(0.45, 0.02), fontsize=12.5, handlelength=0.9, columnspacing=0.9, handletextpad=0.4)

ax = panel(gs[1, 1], 'D', 'Not a quantisation artefact', 'Solved (%), same 200 problems, two different quantised builds')
for dx, col, lab, vals in ((-0.2, BLUE, '3-bit build', [acc('3'), acc('2')]), (0.2, ORANGE, '4-bit build', [q4['3'], q4['2']])):
    ax.bar([i + dx for i in x], vals, width=0.38, color=col, label=lab)
    for i, v in zip(x, vals):
        ax.text(i + dx, v + 3, f'{v:.0f}%', ha='center', fontsize=18, weight='bold', color=INK)
ax.set_xticks(x, ['3 loops (trained)', '2 loops']); pct(ax); ax.set_xlim(-0.6, 1.9)
ax.legend(loc='upper right', fontsize=13.5)
save(fig, 'tweet_summary')
print({k: round(v, 1) for k, v in spc.items()})
