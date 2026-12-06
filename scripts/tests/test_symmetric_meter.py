"""Meter callbacks preserve the original records and expose the actual batch boundaries."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts import symmetric_meter as meter


class FakeEvent:
    def __init__(self,enable_timing):
        if not enable_timing:
            raise ValueError("Expected timed event")
    def record(self):
        pass
    def synchronize(self):
        pass
    def elapsed_time(self,other):
        return 2.5


class DecoderMeterTest(unittest.TestCase):
    def test_whole_batch_charge_and_boundaries(self):
        q=meter.qwen
        def original_sample(model, tokenizer, prompt, args, seed, *, record_probs):
            self.assertFalse(record_probs)
            return ([str(seed)]*8,[],[],None)
        def original_eval(*args):
            for seed in (23,12):
                result=q.sample(None,None,[1],None,seed,record_probs=False)
                self.assertEqual(result[0],[str(seed)]*8)
        def fake_main():
            self.assertEqual(q.load_model("stub"),"stub")
            q.evaluate()
        with TemporaryDirectory() as tmp, patch.object(meter.torch.cuda,"Event",FakeEvent), \
                patch.object(q,"sample",original_sample), patch.object(q,"load_model",lambda x:x), \
                patch.object(q,"evaluate",original_eval), patch.object(q,"main",fake_main):
            folder=Path(tmp)
            meter.decode(folder,[])
            rows=list(meter.replicate.jsonl(folder/"decoder-batches.jsonl"))
            self.assertEqual([r["seed"] for r in rows],[23,12])
            self.assertEqual([r["draws"] for r in rows],[8,8])
            self.assertEqual([r["gpu_seconds"] for r in rows],[.0025,.0025])
            receipt=meter.replicate.read(folder/"decoder-setup.json")
            accounted=sum(r["input_stream_wall_s"] for r in rows)+sum(receipt[k] for k in
                ("pre_generation_wall_s","last_batch_to_evaluator_exit_s","post_generation_wall_s"))
            self.assertAlmostEqual(accounted, receipt["invocation_wall_seconds"],places=7)


if __name__=="__main__":
    unittest.main()
