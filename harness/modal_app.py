"""Inkling 2 Mini loop-count experiment on Modal. Run from the project root:

  python -m modal run harness/modal_app.py --run pilot1
  python -m modal run harness/modal_app.py --run full1 --problems data/problems.jsonl --settings 3,2 --cap 2048

One GPU container per setting. Each appends one JSON line per request attempt to
/vol/runs/<run>/attempts_<setting>.jsonl, so a restarted container resumes where it stopped.
"""
import hashlib, json, os, subprocess, time, urllib.request
from pathlib import Path

import modal

BUILD = 'b12676'
RELEASE = f'https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}'
MODELS = {  # quant -> (url, bytes); stored at /vol/models/<quant>.gguf
    'q3': ('https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/'
           'Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file', 13631779296),
    'q4': ('https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-IQ4_NL.gguf', 17627940768),
}
URL = 'http://127.0.0.1:8777'
CTX = 4096
SAMPLING = {'temperature': 1.0, 'top_k': 50, 'top_p': 1.0}   # the settings shipped in the model file
EFFORTS = {'low': 0.2, 'high': 0.9}
INSTRUCTION = ('Solve the following problem. Finish your reply with a single line in exactly this form:\n'
               'Final answer: <number>\n\nProblem: ')          # keep identical to grader.INSTRUCTION
LOOP = 'inkling2_loop.loop.'
SETTINGS = {  # label -> llama.cpp metadata overrides
    'none': [],                                               # the model as shipped (3 passes)
    '1v': [LOOP + 'count=int:1', LOOP + 'varying=bool:true'],  # exploratory: 1 pass needs the "varying" flag
    **{str(n): [LOOP + f'count=int:{n}'] for n in (2, 3, 4, 5)},
}

# Ubuntu 24.04: the llama.cpp release binaries need glibc 2.38 or newer.
image = (modal.Image.from_registry('ubuntu:24.04', add_python='3.11')
         .apt_install('wget', 'ca-certificates', 'libgomp1', 'libcurl4t64')
         .run_commands('mkdir -p /opt/llama && cd /opt/llama && for f in '
                       f'llama-{BUILD}-bin-ubuntu-cuda-12.8-x64 cudart-llama-{BUILD}-bin-ubuntu-cuda-12.8-x64; '
                       f'do wget -q {RELEASE}/$f.tar.gz && tar -xzf $f.tar.gz && rm $f.tar.gz; done'))
app = modal.App('inkling-loops', image=image)
vol = modal.Volume.from_name('inkling-loops', create_if_missing=True)


@app.function(volumes={'/vol': vol}, timeout=3600)
def download(quant='q3'):
    """Put the model on the volume once; return its SHA-256."""
    url, size = MODELS[quant]
    path = Path(f'/vol/models/{quant}.gguf')
    sha = Path(f'{path}.sha256')
    if not path.exists() or path.stat().st_size != size:
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['wget', '-q', '-c', '-O', str(path), url], check=True)
        sha.unlink(missing_ok=True)
    assert path.stat().st_size == size, f'model is {path.stat().st_size} bytes, expected {size}'
    if not sha.exists():
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        sha.write_text(h.hexdigest())
    vol.commit()
    return sha.read_text()


def post(path, body, timeout=900):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def seed_for(problem_id, sample):
    """Same seed for a problem in every setting, so comparisons are paired."""
    return int(hashlib.sha256(f'{problem_id}/{sample}'.encode()).hexdigest()[:8], 16)


@app.function(gpu='T4', cpu=2, memory=16384, volumes={'/vol': vol}, timeout=10 * 3600)
def run_block(run, label, problems, cap, harness_sha, quant='q3', efforts=tuple(EFFORTS)):
    MODEL = f'/vol/models/{quant}.gguf'
    out = Path(f'/vol/runs/{run}')
    out.mkdir(parents=True, exist_ok=True)
    rows_path, log_path = out / f'attempts_{label}.jsonl', out / f'server_{label}.log'
    block = {'run': run, 'setting': label, 'overrides': SETTINGS[label], 'ctx': CTX, 'cap': cap,
             'sampling': SAMPLING, 'efforts': EFFORTS, 'harness_sha256': harness_sha, 'llama_build': BUILD,
             'model_sha256': Path(MODEL + '.sha256').read_text(), 'quant': quant, 'efforts_run': list(efforts), 'started': time.time(), 'status': 'running',
             'host': os.environ.get('MODAL_TASK_ID', ''), 'checks': {}, 'speed': []}

    def save(status=None):
        if status:
            block.update(status=status, ended=time.time())
        (out / f'block_{label}.json').write_text(json.dumps(block, indent=1))
        vol.commit()

    server = next(Path('/opt/llama').rglob('llama-server'))
    libs = ':'.join(sorted({str(p.parent) for p in Path('/opt/llama').rglob('*.so*')}))
    # Add to the existing library path, never replace it: the NVIDIA driver lives there.
    env = dict(os.environ, LD_LIBRARY_PATH=libs + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    block['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                                  capture_output=True, text=True).stdout.strip()
    devices = subprocess.run([str(server), '--list-devices'], capture_output=True, text=True, env=env)
    block['checks']['cuda_device_listed'] = 'CUDA' in devices.stdout + devices.stderr
    if not block['checks']['cuda_device_listed']:
        block['error'] = (devices.stdout + devices.stderr)[-1500:]
        save('no_gpu')
        return block

    def start():
        args = [str(server), '-m', MODEL, '-ngl', '99', '-c', str(CTX), '--port', URL.rsplit(':', 1)[1], '--parallel', '1']
        for o in SETTINGS[label]:
            args += ['--override-kv', o]
        block['server_args'] = args
        proc = subprocess.Popen(args, stdout=open(log_path, 'a'), stderr=subprocess.STDOUT, env=env)
        deadline = time.time() + 1200
        while time.time() < deadline:
            if proc.poll() is not None:
                return None
            try:
                urllib.request.urlopen(URL + '/health', timeout=2)
                return proc
            except Exception:
                time.sleep(3)
        proc.kill()
        return None

    load_start = time.time()
    proc = start()
    block['load_seconds'] = round(time.time() - load_start, 1)
    if proc is None:
        block['error'] = ''.join(open(log_path, errors='replace').readlines()[-25:])
        save('load_failed')
        return block

    def messages(question):
        return [{'role': 'user', 'content': INSTRUCTION + question}]

    def speed():
        """Fixed benchmark: the same prompt, exactly 128 generated tokens."""
        r = post('/completion', {'prompt': 'Count upward in English words: one, two, three,', 'n_predict': 128,
                                 'ignore_eos': True, 'temperature': 0, 'seed': 1, 'cache_prompt': False})
        block['speed'].append({'at': time.time(), 'tokens_per_second': r['timings']['predicted_per_second'],
                               'tokens': r['timings']['predicted_n']})

    def request(problem, effort, sample):
        return {'messages': messages(problem['question']), 'max_tokens': cap, 'seed': seed_for(problem['id'], sample),
                'cache_prompt': False, 'chat_template_kwargs': {'reasoning_effort': EFFORTS[effort]}, **SAMPLING}

    try:
        speed()                                                     # also warms the model up
        for effort, value in EFFORTS.items():                       # is the effort line really in the prompt?
            try:
                rendered = post('/apply-template', {'messages': messages('1+1'),
                                                    'chat_template_kwargs': {'reasoning_effort': value}})['prompt']
                block['checks'][f'effort_line_{effort}'] = f'Thinking effort level: {value}' in rendered
                block['checks'][f'rendered_prompt_{effort}'] = rendered
            except Exception as e:
                block['checks'][f'effort_line_{effort}'] = f'endpoint unavailable: {e}'
        twice = [post('/v1/chat/completions', {**request(problems[0], 'low', 0), 'max_tokens': 200})['choices'][0]['message']
                 for _ in range(2)]
        block['checks']['same_seed_same_output'] = twice[0] == twice[1]
        speed()
        save()

        done = set()
        if rows_path.exists():
            for line in open(rows_path, encoding='utf-8'):
                row = json.loads(line)
                if row['status'] == 'ok':
                    done.add((row['problem_id'], row['effort'], row['sample']))
        todo = [(p, e) for e in efforts for p in problems if (p['id'], e, 0) not in done]
        restarts = 0
        for i, (problem, effort) in enumerate(todo):
            body = request(problem, effort, 0)
            for attempt in range(1, 4):                             # a failed attempt is logged, then retried twice
                row = {'run': run, 'setting': label, 'problem_id': problem['id'], 'effort': effort,
                       'effort_value': EFFORTS[effort], 'sample': 0, 'attempt': attempt, 'request': body,
                       'started': time.time(), 'host': block['host']}
                try:
                    row['response'] = post('/v1/chat/completions', body)
                    row['status'] = 'ok'
                except Exception as e:
                    row.update(status='error', error=repr(e)[:500])
                row['seconds'] = round(time.time() - row['started'], 3)
                with open(rows_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                if row['status'] == 'ok':
                    break
                if proc.poll() is not None:                         # the server died: restart it, at most twice per block
                    restarts += 1
                    proc = start() if restarts <= 2 else None
                    if proc is None:
                        block['error'] = 'server died and could not be restarted'
                        save('server_crash')
                        return block
            if i % 10 == 9:
                vol.commit()
        speed()
        block['restarts'] = restarts
        save('complete')
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
        vol.commit()
    return block


@app.function(volumes={'/vol': vol}, timeout=600)
def fetch(run):
    return {p.name: p.read_text(encoding='utf-8', errors='replace') for p in Path(f'/vol/runs/{run}').iterdir() if p.is_file()}


@app.local_entrypoint()
def main(run: str, problems: str = 'data/pilot_problems.jsonl', settings: str = 'none,3,2,4,5,1v', cap: int = 2048,
         quant: str = 'q3', gpu: str = 'T4', efforts: str = 'low,high'):
    root = Path(__file__).resolve().parent.parent
    text = (root / problems).read_text(encoding='utf-8')
    items = [json.loads(line) for line in text.splitlines() if line.strip()]
    labels, effort_list = settings.split(','), efforts.split(',')
    assert all(label in SETTINGS for label in labels), f'settings must be among {list(SETTINGS)}'
    assert quant in MODELS and all(e in EFFORTS for e in effort_list)
    harness_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    started = time.time()
    model_sha = download.remote(quant)
    print(f'model sha256 {model_sha}; {len(items)} problems x efforts {effort_list} x settings {labels} on {gpu}')
    fn = run_block if gpu == 'T4' else run_block.with_options(gpu=gpu, memory=24576)
    for block in fn.starmap([(run, label, items, cap, harness_sha, quant, effort_list) for label in labels]):
        speeds = [round(s['tokens_per_second'], 1) for s in block['speed']]
        print(f"  setting {block['setting']:>4}: {block['status']:<12} benchmark tokens/s {speeds} checks "
              f"{ {k: v for k, v in block['checks'].items() if not k.startswith('rendered')} }")
    local = root / 'runs' / run
    local.mkdir(parents=True, exist_ok=True)
    for name, content in fetch.remote(run).items():
        (local / name).write_text(content, encoding='utf-8')
    (local / 'problems.jsonl').write_text(text, encoding='utf-8')
    (local / 'manifest.json').write_text(json.dumps({
        'run': run, 'settings': labels, 'cap': cap, 'ctx': CTX, 'sampling': SAMPLING, 'efforts': EFFORTS,
        'instruction': INSTRUCTION, 'problems_file': problems, 'problems_sha256': hashlib.sha256(text.encode()).hexdigest(),
        'harness_sha256': harness_sha, 'model_sha256': model_sha, 'model_url': MODELS[quant][0], 'quant': quant,
        'gpu': gpu, 'efforts_run': effort_list, 'llama_build': BUILD,
        'started': started, 'ended': time.time()}, indent=1), encoding='utf-8')
    print(f'results in {local}  (wall clock {round((time.time() - started) / 60, 1)} min)')
