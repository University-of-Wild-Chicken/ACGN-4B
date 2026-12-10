import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from v37_published_series import arm_plan
from v37_timeout import checked_with_counterexample


class NegativeRecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        temp = Path(directory.name)
        self.verifier = SimpleNamespace(classes=temp / 'classes', source_root=temp, timeout=60, score=Mock())
        (temp / 'build.json').write_text(json.dumps({'build': {'semantic_classes': 'registered'}}))
        self.row = dict(id='trial', context='sig S {}', source='some S')
        self.candidate = 'no S'
        self.strict = {'id': 4, 'typed': True, 'status': 'TIMEOUT'}
        self.verdict = dict(id=4, typed=True, status='COUNTEREXAMPLE', counterexample=True,
                            counterexample_instance='S={S$0}', scope=3, bitwidth=3, maxseq=3,
                            accepted=False, correctness_reward=0, solver='sat4j', canonical_equal=None,
                            source_ast_sha256='left', candidate_ast_sha256='right')

    def recover(self, verdict):
        self.verifier.score.side_effect = [self.strict, self.strict]
        stdout = '\n'.join(map(json.dumps, [dict(id=4, event='typed'), verdict]))
        with patch('v37_timeout.class_tree', return_value='registered'), patch(
            'v37_timeout.subprocess.run', return_value=SimpleNamespace(stdout=stdout)
        ) as worker:
            result = checked_with_counterexample(self.verifier, self.row, self.candidate, self.verifier.source_root)
        self.assertEqual(json.loads(worker.call_args.kwargs['input']), dict(
            id=4, context=self.row['context'], source=self.row['source'], candidate=self.candidate))
        return result

    def test_same_endpoint_counterexample_is_negative(self):
        r = self.recover(self.verdict)
        self.assertEqual(len(r['strict_timeout_attempts']), 2)
        self.assertEqual(r['canonical_status'], 'TIMEOUT')
        self.assertFalse(r['accepted'])
        self.assertEqual(r['correctness_reward'], 0)

    def test_no_positive_or_witnessless_recovery(self):
        for changes in (dict(status='VERIFIED', accepted=True), dict(counterexample=False),
                        dict(counterexample_instance=''), dict(scope=4)):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                self.recover({**self.verdict, **changes})

    def test_mixed_errors_and_untyped_timeouts_do_not_activate_guard(self):
        for first in (dict(self.strict, status='WORKER_ERROR'), dict(self.strict, typed=False)):
            self.verifier.score.side_effect = [first, self.strict]
            with patch('v37_timeout.subprocess.run') as worker:
                result = checked_with_counterexample(self.verifier, self.row, self.candidate, None)
            self.assertIs(result, self.strict)
            worker.assert_not_called()

    def test_registered_publication_schedule(self):
        standard, escape = 'rloo-all', 'escape-all'
        plan = dict(seeds=[7494, 7495, 7496], pair_order=[[standard, escape], [escape, standard], [standard, escape]])
        self.assertEqual(list(arm_plan(plan)), [(7494, standard, False), (7494, escape, False),
            (7495, escape, False), (7495, standard, True), (7496, standard, True), (7496, escape, True)])
