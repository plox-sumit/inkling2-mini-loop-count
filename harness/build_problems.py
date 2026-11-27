"""Build the problem set from the two public sources in data/raw.

  python -I harness/build_problems.py candidates   -> data/candidates.jsonl (120 easy + 120 hard)
  python -I harness/build_problems.py freeze       -> data/problems.jsonl   (100 easy + 100 hard)

`freeze` drops every candidate that data/verdicts.jsonl does not mark "keep" and takes the
first 100 easy and 20 per difficulty level of the hard ones, in the seeded candidate order.
Problem text is never rewritten: a bad problem is dropped and the next reserve takes its place.
"""
import collections, hashlib, json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, DATA = ROOT / 'data' / 'raw', ROOT / 'data'
SEED = 20261126
INT = re.compile(r'-?\d+')


def read(path):
    return [json.loads(line) for line in open(path, encoding='utf-8') if line.strip()]


def candidates():
    rng = random.Random(SEED)
    easy = []
    for i, row in enumerate(read(RAW / 'gsm8k_test.jsonl')):
        gold = row['answer'].split('####')[-1].strip().replace(',', '')
        if INT.fullmatch(gold):
            easy.append({'id': f'gsm8k-{i}', 'source': 'GSM8K test', 'tier': 'easy', 'level': 0,
                         'question': row['question'], 'gold': gold})
    rng.shuffle(easy)

    by_level = collections.defaultdict(list)
    for row in read(RAW / 'math500_test.jsonl'):
        # integer answers only, and no problem that needs a drawn figure
        if INT.fullmatch(row['answer'].strip()) and '[asy]' not in row['problem']:
            by_level[int(row['level'])].append(
                {'id': 'math500-' + row['unique_id'], 'source': 'MATH-500', 'tier': 'hard', 'level': int(row['level']),
                 'subject': row['subject'], 'question': row['problem'], 'gold': row['answer'].strip()})
    hard = []
    for level in sorted(by_level):
        rng.shuffle(by_level[level])
        hard += by_level[level][:24]
        print(f'  MATH-500 level {level}: {len(by_level[level])} eligible, took {min(24, len(by_level[level]))}')

    out = easy[:120] + hard
    with open(DATA / 'candidates.jsonl', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + '\n' for p in out)
    print(f'wrote {len(out)} candidates ({len(easy[:120])} easy, {len(hard)} hard)')


def pilot():
    """10 problems that are NOT candidates, so the pilot never sees a problem from the real set."""
    used = {p['id'] for p in read(DATA / 'candidates.jsonl')}
    rng = random.Random(SEED + 1)
    easy = [{'id': f'gsm8k-{i}', 'tier': 'easy', 'level': 0, 'question': r['question'],
             'gold': r['answer'].split('####')[-1].strip().replace(',', '')}
            for i, r in enumerate(read(RAW / 'gsm8k_test.jsonl')) if f'gsm8k-{i}' not in used]
    hard = [{'id': 'math500-' + r['unique_id'], 'tier': 'hard', 'level': int(r['level']), 'question': r['problem'],
             'gold': r['answer'].strip()}
            for r in read(RAW / 'math500_test.jsonl')
            if 'math500-' + r['unique_id'] not in used and INT.fullmatch(r['answer'].strip()) and '[asy]' not in r['problem']]
    rng.shuffle(easy), rng.shuffle(hard)
    out = [p for p in easy if INT.fullmatch(p['gold'])][:5]
    for level in range(1, 6):
        out.append(next(p for p in hard if p['level'] == level))
    with open(DATA / 'pilot_problems.jsonl', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + '\n' for p in out)
    print(f'wrote {len(out)} pilot problems')


# Kept by the verifier but flagged as a risk in its report; dropped because reserves allow it.
EXTRA_DROPS = {
    'gsm8k-1171': '"N times more" idiom: N x and (N+1) x readings give different answers',
    'gsm8k-1262': '"N times more" idiom',
    'gsm8k-1152': '"N times more" idiom',
    'gsm8k-696': '"N times more" idiom',
    'math500-test/counting_and_probability/25149.json': 'same problem as math500-test/geometry/1097.json',
}


def freeze():
    keep = {v['id'] for v in read(DATA / 'verdicts.jsonl') if v['verdict'] == 'keep'} - set(EXTRA_DROPS)
    cands = [p for p in read(DATA / 'candidates.jsonl') if p['id'] in keep]
    final = [p for p in cands if p['tier'] == 'easy'][:100]
    for level in range(1, 6):
        final += [p for p in cands if p['level'] == level][:20]
    text = ''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in final)
    (DATA / 'problems.jsonl').write_text(text, encoding='utf-8')
    counts = collections.Counter((p['tier'], p['level']) for p in final)
    print(f'wrote {len(final)} problems', dict(sorted(counts.items())))
    print('sha256', hashlib.sha256(text.encode('utf-8')).hexdigest())
    assert len(final) == 200 and len({p['id'] for p in final}) == 200, 'not enough verified problems for 100 + 5 x 20'


if __name__ == '__main__':
    {'candidates': candidates, 'pilot': pilot, 'freeze': freeze}[sys.argv[1]]()
