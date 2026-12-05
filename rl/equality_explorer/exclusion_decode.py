"""Sample whole Alloy predicates and exclude previously verified finds per input.

Use as a module with --help. The native verifier applies the additional normalized
output filter. Every decoded completion, including an alias, consumes one raw draw.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from transformers import GenerationConfig, LogitsProcessorList

from . import qlora_train as trainer


class TrieNode:
    def __init__(self):
        self.children = {}
        self.terminal = False


class CompletionHistory:
    """Store token bodies, using one terminal flag for all equivalent EOS IDs."""

    def __init__(self, horizon):
        self.root = TrieNode()
        self.horizon = horizon

    def add(self, body):
        if len(body) > self.horizon:
            return
        node = self.root
        for token in body:
            node = node.children.setdefault(token, TrieNode())
        node.terminal = True

    def contains(self, body):
        node = self.root
        for token in body:
            node = node.children.get(token)
            if node is None:
                return False
        return node.terminal


def forbidden(node, stop_ids, at_cap):
    if node is None:
        return ()
    banned = list(stop_ids) if node.terminal else []
    if at_cap:
        banned.extend(token for token, child in node.children.items() if child.terminal)
    return banned


def slot_seed(seed, predicate_id, ordinal):
    return trainer.stable_seed(seed, "exclusion-at-k", predicate_id, ordinal)


class ExcludingSampler:
    """Mask prior completions, then draw from the remaining temperature distribution.

    The transformers decode loop supplies logits and manages attention, cache and
    stopping. Each row uses its own seeded sequence of uniform variates so pairing
    does not depend on other predicates' sampling states or termination times.
    """

    def __init__(self, histories, seeds, width, horizon, stop_ids, temperature, device):
        self.nodes = [h.root for h in histories]
        self.width = width
        self.horizon = horizon
        self.stop_ids = tuple(sorted(stop_ids))
        self.temperature = temperature
        self.step = 0
        uniforms = []
        for seed in seeds:
            rng = random.Random(seed)
            uniforms.append([rng.random() for _ in range(horizon)])
        self.uniforms = torch.tensor(uniforms, device=device, dtype=torch.float64)

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.width
        if step != self.step or not 0 <= step < self.horizon:
            raise RuntimeError("Exclusion sampler was called out of order")
        if step and any(node is not None for node in self.nodes):
            last = input_ids[:, -1].tolist()
            self.nodes = [node.children.get(token) if node else None
                          for node, token in zip(self.nodes, last, strict=True)]
        rows, tokens = [], []
        for i, node in enumerate(self.nodes):
            blocked = forbidden(node, self.stop_ids, step == self.horizon - 1)
            rows.extend([i] * len(blocked))
            tokens.extend(blocked)
        if tokens:
            scores[rows, tokens] = -torch.inf
        probabilities = (scores / self.temperature).softmax(dim=-1)
        cumulative = probabilities.cumsum(dim=-1, dtype=torch.float64)
        total = cumulative[:, -1:]
        thresholds = self.uniforms[:, step:step+1] * total
        sampled = torch.searchsorted(cumulative, thresholds.contiguous(), right=True)
        # An end insertion indicates NaNs, an empty distribution, or invalid logits.
        # scatter_ raises rather than silently substituting a repeated token.
        self.step += 1
        return scores.fill_(-torch.inf).scatter_(1, sampled, 0.0)


@torch.inference_mode()
def draw_batch(model, tokenizer, prompts, histories, seeds, horizon, temperature, stop_ids, *, padded_width=None):
    device = model.get_input_embeddings().weight.device
    longest = max(map(len, prompts))
    width = longest if padded_width is None else padded_width
    if width < longest:
        raise ValueError("Common batch width is shorter than a prompt")
    ids = torch.full((len(prompts), width), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, prompt in enumerate(prompts):
        ids[i, -len(prompt):] = torch.tensor(prompt, dtype=torch.long, device=device)
        mask[i, -len(prompt):] = 1
    sampler = ExcludingSampler(histories, seeds, width, horizon, stop_ids, temperature, device)
    # The processor performs the categorical draw. Greedy token selection reads
    # the one finite entry it returns, without a second draw from a global RNG.
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=horizon,
                              eos_token_id=sorted(stop_ids), pad_token_id=tokenizer.pad_token_id,
                              use_cache=True, disable_compile=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        generated = model.generate(input_ids=ids, attention_mask=mask, generation_config=config,
                                   logits_processor=LogitsProcessorList([sampler]))
    result = []
    for sequence in generated[:, width:].tolist():
        end = next((j for j, token in enumerate(sequence) if token in stop_ids), len(sequence))
        stopped = end < len(sequence)
        tokens = sequence[:end+1] if stopped else sequence
        if not stopped and len(tokens) != horizon:
            raise RuntimeError("Generation ended before a stop token or horizon")
        body = sequence[:end]
        text = tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False).strip()
        result.append((tokens, stopped, text))
    return result


def validated_body(row, tokenizer, stop_ids, horizon):
    tokens = row["token_ids"]
    stopped = row["stopped"]
    if not 1 <= len(tokens) <= horizon or stopped != (tokens[-1] in stop_ids):
        raise ValueError("Invalid terminal token record")
    if not stopped and len(tokens) != horizon:
        raise ValueError("Capped record does not reach the horizon")
    body = tokens[:-1] if stopped else tokens
    if set(body) & stop_ids:
        raise ValueError("Interior stop token found")
    if tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False).strip() != row["candidate"]:
        raise ValueError("Text differs from recorded token body")
    return body


class VerifiedFinds:
    """Mask observed token paths only after the verifier confirms their normalized key."""

    def __init__(self, horizon):
        self.blocked = CompletionHistory(horizon)
        self.keys = set()
        self.spellings = defaultdict(set)

    def apply(self, ack, body, encoded):
        key = ack["normalized_candidate"]
        discovery = ack["discovery"]
        exclude_body = ack["exclude_body"]
        if not isinstance(discovery, bool) or not isinstance(exclude_body, bool):
            raise ValueError("Verifier discovery and exclusion must be booleans")
        if discovery and (not key or key in self.keys):
            raise ValueError("Discovery must introduce a previously unseen normalized key")
        if exclude_body != bool(discovery or key in self.keys):
            raise ValueError("Verifier exclusion disagrees with confirmed finds")
        if key:
            variants = self.spellings[key]
            variants.update((tuple(body), tuple(encoded)))
            if discovery:
                self.keys.add(key)
                for variant in variants:
                    self.blocked.add(variant)
            elif exclude_body:
                self.blocked.add(body)
                self.blocked.add(encoded)


class VerifierFeedback:
    """Wait for a fully written, proposal-bound native verifier decision."""

    def __init__(self, path, timeout):
        self.path = path
        self.timeout = timeout
        self.offset = 0
        self.pending = {}
        self.seen = set()

    def poll(self):
        if not self.path.exists():
            return
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                ack = json.loads(line)
                slot = ack["input_key"], ack["ordinal"]
                if slot in self.seen:
                    raise ValueError("Duplicate verifier decision")
                self.seen.add(slot)
                self.pending[slot] = ack
                self.offset = stream.tell()

    def take(self, record):
        slot = record["input_key"], record["ordinal"]
        deadline = time.monotonic() + self.timeout
        while slot not in self.pending:
            self.poll()
            if slot not in self.pending:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"No verifier decision for {slot} in {self.path}")
                time.sleep(.1)
        ack = self.pending.pop(slot)
        if (any(ack[k] != record[k] for k in ("id", "seed", "candidate"))
                or ack["candidate_sha256"] != hashlib.sha256(record["candidate"].encode()).hexdigest()):
            raise ValueError(f"Verifier decision does not match proposal {slot}")
        return ack


@contextmanager
def writer_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def read_ledger(path):
    saved = {}
    if not path.exists():
        return saved
    with path.open("rb+") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            row = json.loads(line)
            key = row["input_key"], row["ordinal"]
            if key in saved:
                raise ValueError("Repeated draw ordinal in ledger")
            saved[key] = row
    return saved


def file_hash(path):
    return trainer.digest_file(path)


def generate(args):
    schedule = [json.loads(line) for line in args.schedule.open()]
    if not schedule or len({x["input_key"] for x in schedule}) != len(schedule):
        raise ValueError("Expected one unique schedule row per input")
    if len({r["id"] for r in schedule}) != len(schedule):
        raise ValueError("Predicate IDs must be unique for independent seeds")
    seed_history = {}
    if args.history:
        for line in args.history.open():
            row = json.loads(line)
            key = row["input_key"]
            if key in seed_history:
                raise ValueError("Repeated input key in warm history")
            if any(row.get(field) for field in ("candidates", "token_paths", "normalized_keys", "outputs")):
                raise ValueError("The matched evaluation requires empty per-input histories")
            seed_history[key] = row
        if set(seed_history) != {r["input_key"] for r in schedule}:
            raise ValueError("History must have a row for each scheduled input")
        if any(seed_history[r["input_key"]]["id"] != r["id"] for r in schedule):
            raise ValueError("History and schedule predicate IDs disagree")
    parent = json.loads((args.adapter.parent / "report.json").read_text())
    base = json.loads(args.base_receipt.read_text())
    if parent["base_revision"] != base["revision"] or not parent["complete"]:
        raise ValueError("Adapter and base identities disagree")
    for item in base["files"]:
        if file_hash(args.base/item["path"]) != item["sha256"]:
            raise ValueError(f"Base file changed: {item['path']}")
    for artifact,key in (("adapter_model.safetensors","adapter_sha256"),("adapter_config.json","adapter_config_sha256")):
        if file_hash(args.adapter/artifact) != parent[key]:
            raise ValueError("Adapter stage does not match the saved weights or config")
    base_hash = file_hash(args.base_receipt)
    if base_hash != parent["base_receipt_sha256"]:
        raise ValueError("Base receipt differs from the adapter's training receipt")
    protocol = dict(adapter_sha256=parent["adapter_sha256"], adapter_config_sha256=parent["adapter_config_sha256"],
                    base_revision=base["revision"], base_receipt_sha256=base_hash,
                    schedule_sha256=file_hash(args.schedule), history_sha256=file_hash(args.history) if args.history else None,
                    exclusion="previous-sat-verified-nonteacher-outside-candis",
                    raw_budget=args.draw_budget, horizon=args.max_new_tokens, temperature=args.temperature,
                    seed=args.seed, batch_size=args.batch_size, sampler_sha256=file_hash(Path(__file__)),
                    model_loader_sha256=file_hash(Path(trainer.__file__)),
                    runtime={p:version(p) for p in ("torch","transformers","bitsandbytes","peft")})
    proto_path = args.output/"protocol.json"
    if proto_path.exists() and json.loads(proto_path.read_text()) != protocol:
        raise ValueError("Refusing to resume with a different sampling protocol")
    if not proto_path.exists():
        if (args.output/"draws.jsonl").exists():
            raise ValueError("A generation ledger without its protocol cannot be resumed")
        trainer.write_json(proto_path, protocol)
    model, tokenizer, info = trainer.load_model(SimpleNamespace(stage="evaluate", adapter=args.adapter,
                                                    revision=base["revision"], base=args.base),base_hash)
    model.eval()
    native_stops = model.generation_config.eos_token_id
    stop_ids = set(native_stops if isinstance(native_stops,list) else [native_stops])
    stop_ids.discard(None)
    stop_ids.add(tokenizer.eos_token_id)
    if None in stop_ids or tokenizer.pad_token_id is None:
        raise ValueError("Explicit tokenizer EOS and padding token IDs are required")
    prompts = {r["input_key"]:trainer.prompt_tokens(tokenizer,r) for r in schedule}
    if any(not t or len(t)+args.max_new_tokens>2048 for t in prompts.values()):
        raise ValueError("Input exceeds the evaluated context window")
    ledger = args.output/"draws.jsonl"
    saved = read_ledger(ledger)
    expected = {(r["input_key"],i) for r in schedule for i in range(1,args.draw_budget+1)}
    if saved.keys()-expected:
        raise ValueError("Unexpected input or draw ordinal in existing ledger")
    histories = {row["input_key"]: VerifiedFinds(args.max_new_tokens) for row in schedule}
    feedback = VerifierFeedback(args.feedback, args.feedback_timeout)
    pending = {}
    acknowledged = 0

    def acknowledge(key):
        nonlocal acknowledged
        record, body = pending.pop(key)
        ack = feedback.take(record)
        encoded = tokenizer.encode(record["candidate"], add_special_tokens=False)
        histories[key].apply(ack, body, encoded)
        acknowledged += 1

    # Decode independent inputs while earlier waves are scored. Each input's
    # own prior verdict must have arrived before it can take another draw.
    with ledger.open("a") as stream:
        for ordinal in range(1, args.draw_budget + 1):
            for start in range(0, len(schedule), args.batch_size):
                chunk = schedule[start:start + args.batch_size]
                keys = [row["input_key"] for row in chunk]
                if ordinal > 1:
                    for key in keys:
                        acknowledge(key)
                seeds = [slot_seed(args.seed, row["id"], ordinal) for row in chunk]
                masks = [histories[key].blocked for key in keys]
                samples = None
                if any((key, ordinal) not in saved for key in keys):
                    samples = draw_batch(model, tokenizer, [prompts[k] for k in keys], masks,
                                         seeds, args.max_new_tokens, args.temperature, stop_ids)
                new_records = []
                for i, (row, key, mask) in enumerate(zip(chunk, keys, masks, strict=True)):
                    record = saved.get((key, ordinal))
                    known = len(histories[key].keys)
                    if samples is not None:
                        tokens, stopped, text = samples[i]
                        fresh = dict(id=row["id"], input_key=key, ordinal=ordinal, seed=seeds[i],
                                     candidate=text, token_ids=tokens, stopped=stopped,
                                     prior_find_count=known)
                        if record is not None and record != fresh:
                            raise ValueError("Partial batch failed deterministic replay")
                        if record is None:
                            record = fresh
                            new_records.append(record)
                    assert record is not None
                    if (record["id"], record["input_key"], record["ordinal"], record["seed"],
                            record["prior_find_count"]) != (row["id"], key, ordinal, seeds[i], known):
                        raise ValueError("Draw identity, seed or previous find count changed")
                    body = validated_body(record, tokenizer, stop_ids, args.max_new_tokens)
                    if mask.contains(body):
                        raise ValueError("Decoder emitted a previously barred find token body")
                    pending[key] = record, body
                if new_records:
                    stream.write("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                                         for r in new_records))
                    stream.flush()
            print(f"Completed slot {ordinal}/{args.draw_budget} for {len(schedule)} inputs", flush=True)
    for key in list(pending):
        acknowledge(key)
    audited = read_ledger(ledger)
    if set(audited) != expected or acknowledged != len(expected) or feedback.seen != expected:
        raise RuntimeError("Incomplete proposal or verifier ledger")
    trainer.write_json(args.output/"report.json",dict(complete=True,inputs=len(schedule),draws=len(audited),
                       stopped=sum(r["stopped"] for r in audited.values()),stop_ids=sorted(stop_ids),
                       verifier_ledger_sha256=file_hash(args.feedback),
                       ledger_sha256=file_hash(ledger),protocol_sha256=file_hash(proto_path),model=info,**protocol))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("base","base-receipt","adapter","schedule","output","feedback"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--history",type=Path)
    cli.add_argument("--feedback-timeout", type=float, default=600)
    cli.add_argument("--draw-budget",type=int,default=32)
    cli.add_argument("--batch-size",type=int,default=24)
    cli.add_argument("--max-new-tokens",type=int,default=96)
    cli.add_argument("--temperature",type=float,default=.8)
    cli.add_argument("--seed",type=int,default=7493)
    args=cli.parse_args()
    if min(args.draw_budget,args.batch_size,args.max_new_tokens)<1 or not 0 < args.temperature < float("inf"):
        cli.error("Budget, batch size, horizon and temperature must be positive")
    with writer_lock(args.output):
        generate(args)


if __name__=="__main__":
    main()
