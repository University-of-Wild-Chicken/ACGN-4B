#!/usr/bin/env python3
"""Run the published v3.7 arm order with the verifier policy actually used for each arm."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from full_menu_series import ARMS, seal
from replicate import ROOT, digest, read
from v37_cpu import STUDY, load_handoff
from v37_model import DESIGN, registration, validated_index
from v37_recovery_audit import POLICY, RECOVERING_RUNNER, STRICT_RUNNER


def arm_plan(design):
    # Enable recovery at the failed standard arm of 7495 and retain it for both 7496 arms.
    recovery = False
    for seed, arms in zip(design['seeds'], design['pair_order'], strict=True):
        for arm in arms:
            if (seed, arm) == (7495, 'rloo-all'):
                recovery = True
            yield seed, arm, recovery


def invoke(driver, options, log):
    env = dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', PYTHONHASHSEED='7493',
               TOKENIZERS_PARALLELISM='false', PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / 'scripts'))))
    with log.open('x') as out:
        subprocess.run([sys.executable, '-u', str(driver), *map(str, options)], cwd=ROOT, env=env,
                       stdout=out, stderr=subprocess.STDOUT, check=True)


def execute(study, work, base, check_only=False):
    design = registration(study)
    plan = list(arm_plan(design))
    screen = load_handoff(study)
    counts = Counter(screen.budgets.values())
    if sum(screen.budgets.values()) != design['draws_per_seed_arm']:
        raise ValueError('Incomplete CPU allocation')
    _, bank = validated_index(study)
    guarded = ROOT / 'scripts/v37_model.py'
    archived = gzip.decompress((STUDY / 'sources' / f'{STRICT_RUNNER}.py.gz').read_bytes())
    if (sha256(archived).hexdigest() != STRICT_RUNNER or digest(guarded) != RECOVERING_RUNNER
            or digest(ROOT / 'scripts/v37_timeout.py') != POLICY):
        raise ValueError('Frozen model driver or verifier recovery implementation changed')
    for seed, arm, recover in plan:
        print(f"{seed} {arm} ({'counterexample recovery' if recover else 'strict only'})", flush=True)
    if check_only:
        return
    if study == work:
        raise ValueError('Use distinct working and evidence directories')
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp:
        original = Path(tmp) / 'v37_model.py'
        original.write_bytes(archived)
        for seed, arm, recover in plan:
            driver = guarded if recover else original
            destination = study / f'seed-{seed}' / arm
            folder = work / f'seed-{seed}' / arm
            for parent in (folder.parent, destination.parent):
                parent.mkdir(parents=True, exist_ok=True)
            options = ['--study', study, '--work', work, '--base', base, '--seed', seed, '--arm', arm]
            if recover:
                options.append('--counterexample-recovery')
            if not (folder / 'summary.json').exists():
                invoke(driver, ['run', *options], folder.with_suffix('.log'))
            if not (folder / 'prompt-audit.json').exists():
                invoke(driver, ['audit', *options], folder.with_suffix('.audit.log'))
            proto = read(folder / 'protocol.json')
            meta = proto['model_metadata']
            if not (
                proto['seed'] == seed and proto['arm'] == arm and proto['registered_protocol_sha256'] == DESIGN
                and proto['acgn'] == design['release']['commit'] and proto['multiseed_runner_sha256'] == digest(driver)
                and meta.get('strict_timeout_recovery_sha256') == (POLICY if recover else None)
                and meta['bank_sha256'] == bank['build_report']['index_sha256']
                and proto['cpu_draws_sha256'] == screen.summary['draws_sha256']
            ):
                raise ValueError(f'Unexpected search protocol in {folder}')
            seal(folder, destination, *ARMS[arm], expected_counts=counts)
            print(f'Sealed {seed} {arm}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--check', action='store_true', help='Check the handoff, bank, implementation and six-arm schedule without launching CUDA')
    args = parser.parse_args()
    execute(args.study.resolve(), args.work.resolve(), args.base.resolve(), args.check)
