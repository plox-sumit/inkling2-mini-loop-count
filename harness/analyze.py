"""Grade one or more runs and summarise them together:  python -I harness/analyze.py <run-name> [<run-name> ...]

Reads runs/<run>/ (never writes there) and writes analysis/<run>/graded.csv and summary.csv.
Every number printed comes from the attempt log.
"""
import csv, glob, json, math, random, statistics, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grader

ROOT = Path(__file__).resolve().parent.parent
BASELINE = '3'
PASSES = {'none': 48, '1v': 24, '2': 36, '3': 48, '4': 60, '5': 72}          # layer passes per token
RATE = 0.000164 + 2 * 0.0000131 + 16 * 0.00000222                            # $/s: T4 + 2 cores + 16 GiB (Modal, 26 Nov 2026)


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return ((p + z * z / (2 * n)) / d - half, (p + z * z / (2 * n)) / d + half)


def mcnemar_midp(b, c):
    """Two-sided mid-p for b = baseline right / other wrong, c = the reverse."""
    n = b + c
    if not n:
        return 1.0
    pmf = lambda i: math.comb(n, i) * 0.5 ** n
    return min(1.0, 2 * sum(pmf(i) for i in range(min(b, c) + 1)) - pmf(min(b, c)))


def repeated(text, n=5):
    words = text.split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def chart(summary, path):
    """Accuracy against benchmark speed, one point per setting and effort, with 95% intervals. Plain SVG, no libraries."""
    pts = [r for r in summary if r['setting'] != 'none' and r['bench_tps'] != '']
    W, H, L, B, T, R = 760, 460, 70, 60, 40, 30
    xmax = max(r['bench_tps'] for r in pts) * 1.1
    X = lambda v: L + (W - L - R) * v / xmax
    Y = lambda v: H - B - (H - B - T) * v
    colour = {'low': '#1f77b4', 'high': '#d62728'}
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{W / 2}" y="22" text-anchor="middle" font-size="15">Inkling 2 Mini: accuracy against speed by loop passes</text>']
    for i in range(6):
        y = Y(i / 5)
        s.append(f'<line x1="{L}" y1="{y}" x2="{W - R}" y2="{y}" stroke="#ddd"/><text x="{L - 8}" y="{y + 4}" text-anchor="end">{i * 20}%</text>')
    for v in range(0, int(xmax) + 1, 10):
        s.append(f'<text x="{X(v)}" y="{H - B + 18}" text-anchor="middle">{v}</text>')
    s.append(f'<text x="{W / 2}" y="{H - 14}" text-anchor="middle">generation speed, tokens per second (fixed benchmark, one T4)</text>')
    s.append(f'<text x="18" y="{H / 2}" text-anchor="middle" transform="rotate(-90 18 {H / 2})">problems solved</text>')
    row = {id(r): i % 3 for i, r in enumerate(sorted((r for r in pts if r['effort'] == 'low'), key=lambda r: r['bench_tps']))}
    for r in pts:
        x, c = X(r['bench_tps']) + (-5 if r['effort'] == 'low' else 5), colour[r['effort']]
        s.append(f'<line x1="{x}" y1="{Y(r["acc_lo95"])}" x2="{x}" y2="{Y(r["acc_hi95"])}" stroke="{c}" stroke-width="2"/>')
        s.append(f'<circle cx="{x}" cy="{Y(r["accuracy"])}" r="5" fill="{c}"/>')
        if r['effort'] == 'low':
            label = {'1v': '1 pass*'}.get(r['setting'], r['setting'] + ' passes')
            s.append(f'<text x="{X(r["bench_tps"])}" y="{Y(0.75) + 16 * row[id(r)]}" text-anchor="middle" fill="#555">{label} (n={r["n"]})</text>')
    for i, e in enumerate(colour):
        s.append(f'<circle cx="{W - R - 110}" cy="{T + 12 + 20 * i}" r="5" fill="{colour[e]}"/><text x="{W - R - 98}" y="{T + 16 + 20 * i}">{e} effort</text>')
    path.write_text('\n'.join(s) + '</svg>', encoding='utf-8')


def main(*runs):
    out = ROOT / 'analysis' / '+'.join(runs)
    out.mkdir(parents=True, exist_ok=True)
    srcs = [ROOT / 'runs' / r for r in runs]
    problems = {p['id']: p for src in srcs for p in map(json.loads, open(src / 'problems.jsonl', encoding='utf-8'))}
    blocks = {b['setting']: b for src in srcs for b in (json.load(open(f)) for f in glob.glob(str(src / 'block_*.json')))}
    run = '+'.join(runs)

    graded, attempts, errors = {}, 0, 0
    for path in sorted(f for src in srcs for f in glob.glob(str(src / 'attempts_*.jsonl'))):
        for line in open(path, encoding='utf-8'):
            a = json.loads(line)
            attempts += 1
            key = (a['setting'], a['effort'], a['problem_id'], a['sample'])
            if a['status'] != 'ok':
                errors += 1
                continue
            if key in graded:
                continue                                    # only the first successful attempt counts
            r, p = a['response'], problems[a['problem_id']]
            msg, t = r['choices'][0]['message'], r.get('timings', {})
            answer, thinking = msg.get('content') or '', msg.get('reasoning_content') or ''
            capped = r['choices'][0].get('finish_reason') == 'length'
            value = grader.strict(answer)
            graded[key] = {
                'setting': a['setting'], 'effort': a['effort'], 'problem_id': a['problem_id'], 'tier': p['tier'],
                'level': p['level'], 'gold': p['gold'], 'extracted': '' if value is None else str(value),
                'parse_ok': value is not None, 'correct': (not capped) and grader.correct(value, p['gold']),
                'correct_lenient': grader.correct(grader.lenient(answer), p['gold']), 'hit_cap': capped,
                'tokens': r['usage']['completion_tokens'], 'prompt_tokens': r['usage']['prompt_tokens'],
                'thinking_chars': len(thinking), 'answer_chars': len(answer), 'no_thinking': not thinking,
                'repetition': round(repeated(thinking + ' ' + answer), 3),
                'gen_seconds': round(t.get('predicted_ms', 0) / 1000, 3), 'tokens_per_second': t.get('predicted_per_second'),
                'wall_seconds': a['seconds'], 'attempt': a['attempt'], 'grader': grader.VERSION}
    rows = list(graded.values())
    with open(out / 'graded.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r['setting'], r['effort'])].append(r)
    rng, summary, tests = random.Random(0), [], []
    for (setting, effort), g in sorted(groups.items()):
        n, k = len(g), sum(r['correct'] for r in g)
        lo, hi = wilson(k, n)
        bench = [s['tokens_per_second'] for s in blocks.get(setting, {}).get('speed', [])]
        base_bench = [s['tokens_per_second'] for s in blocks.get(BASELINE, {}).get('speed', [])]
        row = {'setting': setting, 'effort': effort, 'n': n, 'correct': k, 'accuracy': round(k / n, 3),
               'acc_lo95': round(lo, 3), 'acc_hi95': round(hi, 3),
               'accuracy_lenient': round(sum(r['correct_lenient'] for r in g) / n, 3),
               'cap_rate': round(sum(r['hit_cap'] for r in g) / n, 3),
               'parse_fail_rate': round(sum(not r['parse_ok'] for r in g) / n, 3),
               'no_thinking_rate': round(sum(r['no_thinking'] for r in g) / n, 3),
               'repetition_rate': round(sum(r['repetition'] > 0.5 for r in g) / n, 3),
               'median_tokens': statistics.median(r['tokens'] for r in g),
               'median_gen_seconds': round(statistics.median(r['gen_seconds'] for r in g), 1),
               'median_run_tps': round(statistics.median(r['tokens_per_second'] for r in g), 1),
               'bench_tps': round(statistics.median(bench), 1) if bench else '',
               'bench_ratio_vs_3': round(statistics.median(bench) / statistics.median(base_bench), 2) if bench and base_bench else '',
               'expected_ratio': round(PASSES[BASELINE] / PASSES[setting], 2),
               'tokens_per_correct': round(sum(r['tokens'] for r in g) / k) if k else '',
               'seconds_per_correct': round(sum(r['gen_seconds'] for r in g) / k, 1) if k else ''}
        base = {r['problem_id']: r['correct'] for r in groups.get((BASELINE, effort), [])}
        pairs = [(base[r['problem_id']], r['correct']) for r in g if r['problem_id'] in base]
        if setting not in (BASELINE, 'none') and pairs:
            b, c = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
            boots = sorted(sum(y - x for x, y in rng.choices(pairs, k=len(pairs))) / len(pairs) for _ in range(5000))
            row.update(diff_vs_3=round((c - b) / len(pairs), 3), diff_lo95=round(boots[125], 3), diff_hi95=round(boots[4875], 3),
                       mcnemar_midp=round(mcnemar_midp(b, c), 4))
            tests.append(row)
        summary.append(row)
    for rank, row in enumerate(sorted(tests, key=lambda r: r['mcnemar_midp'])):        # Holm step-down
        row['holm_p'] = round(min(1.0, row['mcnemar_midp'] * (len(tests) - rank)), 4)
    for i, row in enumerate(sorted(tests, key=lambda r: r['mcnemar_midp'])):
        if i:
            row['holm_p'] = max(row['holm_p'], prev)
        prev = row['holm_p']
    fields = list(dict.fromkeys(k for r in summary for k in r))
    with open(out / 'summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(), w.writerows(summary)

    chart(summary, out / 'chart.svg')
    print(f'{run}: {len(rows)} graded answers from {attempts} attempts ({errors} failed attempts)')
    show = ['setting', 'effort', 'n', 'accuracy', 'acc_lo95', 'acc_hi95', 'cap_rate', 'parse_fail_rate', 'median_tokens',
            'median_run_tps', 'bench_tps', 'bench_ratio_vs_3', 'expected_ratio', 'seconds_per_correct', 'diff_vs_3', 'holm_p']
    print(' | '.join(show))
    for r in summary:
        print(' | '.join(str(r.get(c, '')) for c in show))

    print('\nblocks:')
    seconds = 0
    for s, b in sorted(blocks.items()):
        dur = b.get('ended', b['started']) - b['started']
        seconds += dur
        checks = {k: v for k, v in b['checks'].items() if not k.startswith('rendered')}
        print(f"  {s:>4}: {b['status']:<12} {dur / 60:5.1f} min, load {b.get('load_seconds', '-')} s, {b.get('gpu', '')}, checks {checks}")
        if b.get('error'):
            print('        ' + b['error'].strip().splitlines()[-1][:200])
    print(f'GPU container time {seconds / 3600:.2f} h, estimated cost ${seconds * RATE:.2f}')

    same = [(graded[k]['extracted'], graded[k]['tokens']) == (graded[('3',) + k[1:]]['extracted'], graded[('3',) + k[1:]]['tokens'])
            for k in graded if k[0] == 'none' and ('3',) + k[1:] in graded]
    if same:
        print(f'identity check (no override vs override = 3): {sum(same)} of {len(same)} answers identical')
    lengths = sorted(r['tokens'] for r in rows if r['setting'] == BASELINE and not r['hit_cap'])
    if lengths:
        print(f'baseline answer length: median {statistics.median(lengths)}, 95th percentile {lengths[int(0.95 * (len(lengths) - 1))]}, max {lengths[-1]}')


if __name__ == '__main__':
    main(*sys.argv[1:])
