"""Recover a strict verifier double timeout only when the original formulas have a concrete mismatch."""
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from replicate import digest
from rl.equality_explorer.score_exclusion import checked_native
from rl.equality_explorer.verifier_build import class_tree


def checked_with_counterexample(verifier, row, text, semantic):
    attempts = []

    def score(context, source, candidate):
        start = time.monotonic()
        result = verifier.score(context, source, candidate)
        attempts.append(dict(status=result['status'], typed=result['typed'], seconds=time.monotonic() - start))
        return result

    traced = SimpleNamespace(classes=verifier.classes, source_root=verifier.source_root, score=score)
    strict = checked_native(traced, row, text, semantic)
    if len(attempts) != 2 or not all(a['status'] == 'TIMEOUT' and a['typed'] for a in attempts):
        return strict
    if semantic is None or verifier.timeout != 60:
        raise RuntimeError('Unexpected verifier bindings for double-timeout recovery')
    receipt = json.loads((verifier.classes.parent / 'build.json').read_text())['build']
    if class_tree(semantic) != receipt['semantic_classes']:
        raise RuntimeError('Semantic worker differs from the pinned v3.7 verifier build')
    request = dict(id=strict['id'], context=row['context'], source=row['source'], candidate=text)
    argv = ['java', '-Xmx768m', '-XX:ActiveProcessorCount=2', '-Dorg.slf4j.simpleLogger.defaultLogLevel=error',
            '-cp', os.pathsep.join((str(semantic), str(verifier.classes), str(verifier.source_root / 'lib/*'))),
            'explorer.SemanticVerifier']
    result = subprocess.run(argv, input=json.dumps(request) + '\n', text=True, capture_output=True,
                            cwd=verifier.source_root, check=True, timeout=90)
    typed, verdict = map(json.loads, result.stdout.splitlines())
    if not (
        typed == {'id': strict['id'], 'event': 'typed'} and verdict['id'] == strict['id']
        and verdict['scope'] == verdict['bitwidth'] == verdict['maxseq'] == 3
        and verdict['status'] == 'COUNTEREXAMPLE' and verdict['counterexample'] is True
        and verdict['typed'] is True and verdict['accepted'] is False and verdict['correctness_reward'] == 0
        and verdict['solver'] == 'sat4j' and verdict['counterexample_instance']
        and verdict['source_ast_sha256'] and verdict['candidate_ast_sha256']
        and verdict['canonical_equal'] is None and 'command_rules' not in verdict
    ):
        raise RuntimeError(f'No concrete counterexample under the original declarations for {row["id"]}: {verdict}')
    verdict.update(canonical_status='TIMEOUT', strict_timeout_attempts=attempts,
                   recovery='strict-double-timeout-concrete-mismatch', recovery_policy_sha256=digest(Path(__file__)))
    return verdict


def guard_frontier(engine):
    # Each call to v37_cpu.frontier_type creates a separate module for this seed and release.
    # Keep the generic Frontier and all historical experiments on their original verifier policy.
    local = engine.__init__.__globals__
    if local['checked_native'] is not checked_native:
        raise RuntimeError('Unexpected frontier verifier binding')
    local['checked_native'] = checked_with_counterexample
    return engine
