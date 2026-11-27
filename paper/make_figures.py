"""Figures and extra statistics for the paper. Reads analysis/ and runs/, writes paper/fig_*.svg and paper/stats.json.

usage (project root):  python paper/make_figures.py
"""
import csv, glob, json, math, statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('svg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'paper'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
INK, INK2, GRID = '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'svg.fonttype': 'none', 'font.family': 'sans-serif', 'font.sans-serif': ['Segoe UI', 'DejaVu Sans'],
                     'font.size': 9, 'axes.edgecolor': '#999999', 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False})
ORDER = ['1v', '2', '3', '4', '5']
NAME = {'1v': '1 pass*', '2': '2 passes', '3': '3 passes', '4': '4 passes', '5': '5 passes'}
PASSES = {'1v': 1, '2': 2, '3': 3, '4': 4, '5': 5}
LAYERS = {'1v': 24, '2': 36, '3': 48, '4': 60, '5': 72}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    c = (p + z * z / (2 * n)) / d
    return c - h, c + h


def rows(run):
    return list(csv.DictReader(open(ROOT / 'analysis' / run / 'graded.csv', encoding='utf-8')))


def texts(*runs):
    t = {}
    for run in runs:
        for f in glob.glob(str(ROOT / 'runs' / run / 'attempts_*.jsonl')):
            for line in open(f, encoding='utf-8'):
                a = json.loads(line)
                if a['status'] == 'ok':
                    m = a['response']['choices'][0]['message']
                    t.setdefault((a['setting'], a['effort'], a['problem_id']), ((m.get('reasoning_content') or ''), (m.get('content') or '')))
    return t


def bench(*runs):
    s = {}
    for run in runs:
        for f in glob.glob(str(ROOT / 'runs' / run / 'block_*.json')):
            b = json.load(open(f))
            s[b['setting']] = statistics.median(x['tokens_per_second'] for x in b['speed'])
    return s


def save(fig, name):
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


G = rows('full1+explore1')
Q4 = rows('q4full1')
T = texts('full1', 'explore1')
T4 = texts('q4full1')
SPEED = bench('full1', 'explore1')
SPEED4 = bench('q4full1')
probs = {json.loads(l)['id']: json.loads(l) for l in open(ROOT / 'data/problems.jsonl', encoding='utf-8')}
sub50 = {json.loads(l)['id'] for l in open(ROOT / 'data/problems_exploratory.jsonl', encoding='utf-8')}
truth = lambda r: r == 'True'
stats = {}

# ---------- accuracy per setting and effort, full set and the common 50-problem subset
acc = {}
for s in ORDER:
    for e in ('low', 'high'):
        g = [r for r in G if r['setting'] == s and r['effort'] == e]
        g50 = [r for r in g if r['problem_id'] in sub50]
        k, k50 = sum(truth(r['correct']) for r in g), sum(truth(r['correct']) for r in g50)
        acc[(s, e)] = dict(n=len(g), k=k, ci=wilson(k, len(g)), n50=len(g50), k50=k50, ci50=wilson(k50, len(g50)))
stats['accuracy'] = {f'{s}/{e}': {**v, 'ci': [round(x, 3) for x in v['ci']], 'ci50': [round(x, 3) for x in v['ci50']]} for (s, e), v in acc.items()}

# ---------- Figure 1: the loop schematic
fig, ax = plt.subplots(figsize=(6.6, 1.9))
ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis('off')
def box(x, w, label, fc, ec):
    ax.add_patch(FancyBboxPatch((x, 6), w, 9, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, 10.5, label, ha='center', va='center', fontsize=8.5, color=INK)
box(1, 8, 'embed', '#f4f4f4', '#999999')
box(12, 16, 'layers 0–5\n(run once)', '#f4f4f4', '#999999')
box(32, 34, 'layers 6–17: loop core\n(shared weights, run N times)', '#dcebfb', BLUE)
box(70, 16, 'layers 18–23\n(run once)', '#f4f4f4', '#999999')
box(90, 8.5, 'head', '#f4f4f4', '#999999')
for x0, x1 in ((9.6, 11.4), (28.6, 31.4), (66.6, 69.4), (86.6, 89.4)):
    ax.annotate('', (x1, 10.5), (x0, 10.5), arrowprops=dict(arrowstyle='-|>', color='#777777', lw=1))
ax.annotate('', (36, 15.8), (62, 15.8), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.3, connectionstyle='arc3,rad=0.35'))
ax.text(49, 26.5, 'repeat: N = 3 as trained; N = 1, 2, 4, 5 tested here', ha='center', fontsize=8, color=BLUE)
ax.text(51, 2.2, 'layer passes per token = 12 + 12·N   (24, 36, 48, 60, 72 for N = 1…5)', ha='center', fontsize=7.8, color=INK2)
save(fig, 'fig_1_loop')

# ---------- Figure 2: accuracy by loop count
fig, ax = plt.subplots(figsize=(6.2, 3.0))
for e, c, dx in (('low', BLUE, -0.09), ('high', ORANGE, 0.09)):
    xs = [PASSES[s] + dx for s in ORDER]
    ys = [100 * acc[(s, e)]['k'] / acc[(s, e)]['n'] for s in ORDER]
    lo = [y - 100 * acc[(s, e)]['ci'][0] for s, y in zip(ORDER, ys)]
    hi = [100 * acc[(s, e)]['ci'][1] - y for s, y in zip(ORDER, ys)]
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt='o', ms=6, color=c, ecolor=c, elinewidth=1.4, capsize=0,
                mec='white', mew=1.2, label=f'{e} effort', zorder=3)
    for x, y in zip(xs, ys):
        ax.text(x + (-0.12 if e == 'low' else 0.12), y + (4 if y < 50 else -9), f'{y:.0f}', ha='right' if e == 'low' else 'left',
                fontsize=7.5, color=INK2)
ax.set_xticks([1, 2, 3, 4, 5], [f"{NAME[s]}\n(n={acc[(s, 'low')]['n']})" for s in ORDER])
ax.set_ylim(-3, 105); ax.set_ylabel('problems solved (%)'); ax.set_xlim(0.5, 5.5)
ax.axvspan(2.75, 3.25, color='#dcebfb', zorder=0, lw=0)
ax.text(3, 101, 'trained setting', ha='center', fontsize=7.5, color=BLUE)
ax.legend(loc='upper right', fontsize=8)
save(fig, 'fig_2_accuracy')

# ---------- Figure 3: measured against predicted speed
fig, ax = plt.subplots(figsize=(6.2, 2.8))
base = SPEED['3'] * LAYERS['3']
xx = [x / 10 for x in range(220, 760)]
ax.plot(xx, [base / x for x in xx], color='#aaaaaa', lw=1.2, ls='--', zorder=1)
ax.text(68, 33, 'dashed: prediction, speed ∝ 1 / layer passes', fontsize=7.5, color=INK2, ha='center')
for s in ORDER:
    ax.plot(LAYERS[s], SPEED[s], 'o', ms=7, color=BLUE, mec='white', mew=1.2, zorder=3)
    ax.text(LAYERS[s] + 1.2, SPEED[s] + 1.2, f"{NAME[s]}: {SPEED[s]:.1f} tok/s ({SPEED[s] / SPEED['3']:.2f}×)", fontsize=7.5, color=INK)
ax.set_xlabel('layer passes per generated token'); ax.set_ylabel('tokens per second (Tesla T4)')
ax.set_xlim(20, 82); ax.set_ylim(0, 65)
save(fig, 'fig_3_speed')
stats['speed_q3'] = {s: round(SPEED[s], 1) for s in ORDER}
stats['speed_q4'] = {s: round(v, 1) for s, v in SPEED4.items()}

# ---------- Figure 4: what each answer ended as
cats = [('correct', BLUE), ('wrong number', ORANGE), ('no valid final line', AQUA), ('cut off at 2,048 tokens', YELLOW)]
def outcome(r):
    if truth(r['hit_cap']):
        return 'cut off at 2,048 tokens'
    if truth(r['correct']):
        return 'correct'
    return 'wrong number' if truth(r['parse_ok']) else 'no valid final line'
labels, shares = [], []
for s in ORDER:
    for e in ('low', 'high'):
        g = [r for r in G if r['setting'] == s and r['effort'] == e]
        cnt = defaultdict(int)
        for r in g:
            cnt[outcome(r)] += 1
        labels.append(f'{NAME[s]}, {e}'); shares.append([100 * cnt[c] / len(g) for c, _ in cats])
stats['outcomes'] = dict(zip(labels, [[round(x, 1) for x in s] for s in shares]))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for i, (lab, sh) in enumerate(zip(labels[::-1], shares[::-1])):
    left = 0
    for (c, col), w in zip(cats, sh):
        if w:
            ax.barh(i, w - 0.4 if w > 0.8 else w, left=left + (0.2 if w > 0.8 else 0), height=0.72, color=col, lw=0)
            if w >= 9:
                ax.text(left + w / 2, i, f'{w:.0f}', ha='center', va='center', fontsize=7, color='white' if col == BLUE else INK)
        left += w
ax.set_yticks(range(len(labels)), labels[::-1], fontsize=8)
ax.set_xlim(0, 100); ax.set_xlabel('share of answers (%)'); ax.grid(axis='y', visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in cats], labels=[c for c, _ in cats],
          ncol=4, loc='lower center', bbox_to_anchor=(0.45, 1.0), fontsize=7.5, handlelength=1, columnspacing=1.2)
save(fig, 'fig_4_outcomes')

# ---------- Figure 5: accuracy by difficulty (3 against 2 passes, 200 problems)
tiers = ['easy', '1', '2', '3', '4', '5']
fig, ax = plt.subplots(figsize=(6.2, 2.8))
tier_tab = {}
for s, col in (('3', BLUE), ('2', ORANGE)):
    for e, ls, mk in (('low', '-', 'o'), ('high', '--', 's')):
        ys = []
        for t in tiers:
            g = [r for r in G if r['setting'] == s and r['effort'] == e and (r['tier'] == 'easy' if t == 'easy' else (r['tier'] != 'easy' and r['level'] == t))]
            ys.append(100 * sum(truth(r['correct']) for r in g) / len(g)); tier_tab[f'{s}/{e}/{t}'] = f"{sum(truth(r['correct']) for r in g)}/{len(g)}"
        ax.plot(range(6), ys, ls=ls, marker=mk, ms=5, color=col, lw=1.6, mec='white', mew=1, label=f'{NAME[s]}, {e} effort')
ax.set_xticks(range(6), ['GSM8K\n(n=100)'] + [f'MATH L{t}\n(n=20)' for t in tiers[1:]])
ax.set_ylim(-3, 105); ax.set_ylabel('problems solved (%)')
ax.legend(ncol=2, fontsize=7.5, loc='center right', bbox_to_anchor=(1.0, 0.55))
save(fig, 'fig_5_difficulty')
stats['by_tier'] = tier_tab

# ---------- Figure 6: how long the answers are (low effort, cumulative)
fig, ax = plt.subplots(figsize=(6.2, 2.8))
cols = dict(zip(ORDER, [MAGENTA, ORANGE, BLUE, AQUA, YELLOW]))
for s in ORDER:
    tok = sorted(int(r['tokens']) for r in G if r['setting'] == s and r['effort'] == 'low')
    xs = [0] + tok; ys = [0] + [100 * (i + 1) / len(tok) for i in range(len(tok))]
    ax.step(xs, ys, where='post', color=cols[s], lw=1.8)
    below = 100 * sum(t < 2048 for t in tok) / len(tok)
    ax.text(2080, below, f'{NAME[s]}', fontsize=7.5, va='center', color=INK)
ax.set_xlim(0, 2350); ax.set_ylim(0, 102)
ax.set_xlabel('tokens generated (thinking + answer), low effort'); ax.set_ylabel('answers finished (%)')
ax.axvline(2048, color='#999999', lw=0.8, ls=':'); ax.text(2030, 72, 'cap', ha='right', fontsize=7.5, color=INK2)
save(fig, 'fig_6_length')

# ---------- Figure 7: degeneration curve, distinct-word share per 64-word window (low effort)
W = 64
curve = {}
for s in ORDER:
    per = defaultdict(list)
    for (ss, e, pid), (think, ans) in T.items():
        if ss != s or e != 'low':
            continue
        words = (think + ' ' + ans).split()
        for i in range(0, len(words) - W + 1, W):
            win = words[i:i + W]; per[i // W].append(len(set(win)) / W)
    curve[s] = [(i, statistics.mean(v), len(v)) for i, v in sorted(per.items()) if len(v) >= 20]
fig, ax = plt.subplots(figsize=(6.2, 2.8))
for s in ORDER:
    if curve[s]:
        ax.plot([W * (i + 0.5) for i, _, _ in curve[s]], [100 * m for _, m, _ in curve[s]], color=cols[s], lw=1.8, marker='o', ms=3, label=NAME[s])
ax.legend(loc='lower left', ncol=5, fontsize=7.5, handlelength=1.5, columnspacing=1.2)
ax.set_xlabel('position in the reply (words)'); ax.set_ylabel('distinct words per 64-word window (%)')
ax.set_ylim(0, 100); ax.set_xlim(0, None)
save(fig, 'fig_7_degeneration')
stats['degeneration'] = {s: [(W * (i + 0.5), round(100 * m, 1), n) for i, m, n in c[:3]] + ([(W * (c[-1][0] + 0.5), round(100 * c[-1][1], 1), c[-1][2])] if c else []) for s, c in curve.items()}

# ---------- chat-format token leakage: the model writes its own end-of-message marker and keeps going
leak = {}
for name, tt in (('q3', T), ('q4', T4)):
    for s in ORDER:
        for e in ('low', 'high'):
            g = [v for (ss, ee, _), v in tt.items() if ss == s and ee == e]
            if g:
                k = sum('<|end_message|>' in (a + b) or '<|message_' in (a + b) for a, b in g)
                leak[f'{name}/{s}/{e}'] = [k, len(g)]
stats['leak'] = leak

# ---------- Figure 8: 3-bit against 4-bit, low effort, 200 problems
q4acc = {s: sum(truth(r['correct']) for r in Q4 if r['setting'] == s) for s in ('3', '2')}
fig, ax = plt.subplots(figsize=(6.2, 1.9))
for j, (lab, col, vals) in enumerate((('3-bit UD-Q3_K_XL (T4)', BLUE, {s: acc[(s, 'low')]['k'] for s in ('3', '2')}),
                                      ('4-bit IQ4_NL (A10-class)', ORANGE, q4acc))):
    for i, s in enumerate(('3', '2')):
        k = vals[s]; lo, hi = wilson(k, 200); y = i + (j - 0.5) * 0.28
        ax.errorbar(100 * k / 200, y, xerr=[[100 * (k / 200 - lo)], [100 * (hi - k / 200)]], fmt='o', ms=7, color=col,
                    elinewidth=1.4, mec='white', mew=1.2, label=lab if i == 0 else None)
        ax.text(100 * hi + 1.5, y, f'{100 * k / 200:.1f}%', va='center', fontsize=7.5, color=INK2)
ax.set_yticks([0, 1], ['3 passes', '2 passes']); ax.invert_yaxis(); ax.set_xlim(0, 108)
ax.set_xlabel('problems solved (%), low effort, n = 200'); ax.grid(axis='y', visible=False)
ax.legend(loc='center right', fontsize=7.5)
save(fig, 'fig_8_replication')

# ---------- which problems survive at 2 passes, and do the two builds agree?
s3 = {r['problem_id'] for r in G if r['setting'] == '2' and r['effort'] == 'low' and truth(r['correct'])}
s4 = {r['problem_id'] for r in Q4 if r['setting'] == '2' and truth(r['correct'])}
s3h = {r['problem_id'] for r in G if r['setting'] == '2' and r['effort'] == 'high' and truth(r['correct'])}
p_overlap = len(s3) * len(s4) / 200
stats['survivors'] = dict(q3_low=len(s3), q4_low=len(s4), both=len(s3 & s4), expected_if_independent=round(p_overlap, 2),
                          q3_low_and_high=len(s3 & s3h), q3_high=len(s3h),
                          tiers_q3_low=sorted(probs[p]['tier'] + str(probs[p]['level']) for p in s3))
# paired discordance for 2 against 3 passes
disc = {}
for name, rr, efforts in (('q3', G, ('low', 'high')), ('q4', Q4, ('low',))):
    for e in efforts:
        b3 = {r['problem_id']: truth(r['correct']) for r in rr if r['setting'] == '3' and r['effort'] == e}
        b2 = {r['problem_id']: truth(r['correct']) for r in rr if r['setting'] == '2' and r['effort'] == e}
        disc[f'{name}/{e}'] = dict(only3=sum(b3[p] and not b2[p] for p in b3), only2=sum(b2[p] and not b3[p] for p in b3),
                                   both=sum(b2[p] and b3[p] for p in b3), neither=sum(not b2[p] and not b3[p] for p in b3))
stats['discordance'] = disc
# median tokens per setting/effort, and answers that are correct but long
stats['median_tokens'] = {f'{s}/{e}': statistics.median(int(r['tokens']) for r in G if r['setting'] == s and r['effort'] == e) for s in ORDER for e in ('low', 'high')}
json.dump(stats, open(OUT / 'stats.json', 'w'), indent=1)
print(json.dumps({k: stats[k] for k in ('leak', 'survivors', 'discordance', 'degeneration', 'speed_q4')}, indent=1))
