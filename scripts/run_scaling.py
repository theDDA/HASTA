"""Run three timing repetitions and save timing, metadata and diagnostics."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('deck', type=Path)
parser.add_argument('--workdir', required=True, type=Path)
args = parser.parse_args()
repo = Path(__file__).resolve().parents[1]
deck = args.deck.resolve()
config = tomllib.loads(deck.read_text())
expected_steps = round(config['propagate']['t_final']/config['propagate']['dt'])
out = args.workdir.resolve()
out.mkdir(parents=True, exist_ok=True)
shutil.copy2(deck, out / 'config_used.toml')
env = dict(os.environ, PYTHON=sys.executable, PYTHONPATH=str(repo/'src'))
pipeline = repo / 'scripts/run_pipeline.sh'
if not pipeline.exists(): pipeline = repo / 'scripts/run.sh'
records = []
for rep in range(1, 4):
    target = out / f'rep{rep}'
    if target.exists(): raise RuntimeError(f'Refusing to overwrite {target}')
    scratch = Path(tempfile.mkdtemp(prefix=f'hasta-scaling-{deck.stem}-r{rep}-', dir='/dev/shm'))
    print(f'=== TIMING REP {rep}/3 scratch={scratch} ===', flush=True)
    subprocess.run(['bash', str(pipeline), str(deck), '--workdir', str(scratch)],
                   cwd=repo, env=env, check=True)
    timing = json.loads((scratch/'propagation/timing.json').read_text())
    iters = json.loads((scratch/'propagation/bicgstab_iters.json').read_text())
    assert math.isfinite(timing['wall_time_s']) and timing['wall_time_s'] > 0
    assert timing['n_steps'] == iters['n_steps'] == expected_steps
    for key in ['n_failures', 'n_nan_detected', 'eager_fallback_steps']:
        assert key in iters and iters[key] == 0, (key, iters.get(key))
    norms = np.load(scratch/'propagation/norm_energy.npy', allow_pickle=False)
    assert norms.ndim == 2 and norms.shape[1] == 3 and len(norms) > 0
    assert np.isfinite(norms).all() and (norms[:,1] >= 0).all()
    assert norms[-1,0] >= config['propagate']['t_final'] - 11*config['propagate']['dt']
    target.mkdir()
    for stage in ['ground', 'propagation']:
        dest = target/stage; dest.mkdir()
        for name in ['timing.json', 'run_config.json', 'bicgstab_iters.json',
                     'norm_energy.npy', 't_arr.npy', 'A_t.npy', 'alpha_t.npy',
                     'A_x_t.npy', 'A_y_t.npy']:
            src = scratch/stage/name
            if src.exists(): shutil.copy2(src, dest/name)
    records.append(dict(repetition=rep, **timing))
    (out/'repetitions.json').write_text(json.dumps(records, indent=2)+'\n')
    shutil.rmtree(scratch)
source = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted((repo/'src').rglob('*')) if p.suffix in {'.py', '.cu', '.h', '.cuh'}}
(out/'source_sha256.json').write_text(json.dumps(source, indent=2)+'\n')
print('SCALING_COMPLETE: 3 successful repetitions; compact results retained.', flush=True)
