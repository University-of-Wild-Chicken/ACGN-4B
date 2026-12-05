"""RAG-conditioned LoRA policy updates and matched generation from a frozen retrieval bank."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .mutation_membership import normalize_menu
from . import qlora_train as trainer, transfer_check, vocab
from .exclusion_decode import VerifiedFinds, draw_batch
from .exclusion_mutation import mutation_menu
from .exclusion_oracle import ExclusionOracle
from .qlora_oracle import input_key, verify_build
from .score_exclusion import checked_native
from .train_mined import BlindRewarder, rows
from .verifier import Verifier


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def native(args, folder):
    spec = importlib.util.spec_from_file_location("hybrid_normalization", args.normalizer_runtime)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)
    verify_build(args.classes, args.normalizer, args.release)
    with ExitStack() as stack:
        norm = stack.enter_context(provider.bind()(args.normalizer, args.release))
        worker = stack.enter_context(Verifier(args.classes, args.release, timeout=60))
        folder.mkdir(parents=True, exist_ok=True)
        transfer = transfer_check.Worker(transfer_check.build(folder, args.release), timeout=60)
        stack.callback(transfer.close)
        cache = {}

        def verify(row, candidate):
            key = row["input_key"], candidate
            if key not in cache:
                cache[key] = checked_native(worker, row, candidate, args.semantic_classes)
            return cache[key]

        def larger(row, candidate):
            for _ in range(2):
                checks = transfer.check({**row, "candidate": candidate})["checks"]
                if all(s["status"] not in ("ERROR", "TIMEOUT") for s in checks):
                    return checks
            raise RuntimeError(f"Scope 4/5 worker failed for {row['id']}")

        yield norm, verify, larger


def aligned_teacher(original, query):
    src = list(vocab.lex(original["context"] + " " + original["source"]))
    dst = list(vocab.lex(query["context"] + " " + query["source"]))
    if src == dst:
        return original["target"]
    links = {}
    for a, b in zip(src, dst, strict=True):
        if len(a) > 1 and a[0] in "SFV" and a[1:].isdigit():
            if links.setdefault(a, b) != b:
                raise ValueError("Alpha alignment is not injective")
        elif a != b:
            raise ValueError("Teacher source differs structurally from query")
    if len(set(links.values())) != len(links):
        raise ValueError("Ambiguous teacher renaming")
    # Teacher-local binders absent in the source need fresh names.
    occupied = set(links.values())
    target = list(vocab.lex(original["target"]))
    for tok in target:
        if len(tok) > 1 and tok[0] in "SFV" and tok[1:].isdigit() and tok not in links:
            if tok[0] != "V":
                raise ValueError("Teacher references an undeclared atom")
            new = next("V"+str(i) for i in range(256) if "V"+str(i) not in occupied)
            links[tok] = new
            occupied.add(new)
    return " ".join(links.get(t,t) for t in target)


def prepare(args):
    cohort = list(rows(args.schedule))
    by_key = {r["input_key"]: r for r in cohort}
    teachers = defaultdict(set)
    for row in rows(args.data):
        if row["split"] != "train":
            continue
        key = input_key(row)
        if key in by_key:
            answer = aligned_teacher(row, by_key[key])
            if not answer.strip():
                raise ValueError("Teacher answer cannot be empty")
            teachers[key].add(answer)
    refs = {}
    with native(args, args.output/"prepare-classes") as (norm, verify, _):
        for row in cohort:
            key, context = row["input_key"], row["context"]
            src = norm.normalize(context, row["source"])
            targets = [norm.normalize(context, t) for t in sorted(teachers[key])]
            if not targets or src.get("unresolved_obligations") or any(t.get("unresolved_obligations") for t in targets):
                raise ValueError(f"Unresolved teacher or source for scheduled input {key}")
            entries, uncertain = normalize_menu(mutation_menu(context, row["source"]), context, norm.normalize,
                                                lambda candidate: verify(row, candidate))
            refs[key] = dict(source=src["normalized_sha256"], source_ast=src["ast_sha256"],
                             teachers=sorted({t["normalized_sha256"] for t in targets}),
                             menu=entries, unresolved_menu=uncertain)
    trainer.write_json(args.output/"training-references.json", refs)
    exclusions = args.output/"blind/selected-reward-exclusions.jsonl"
    exclusions.parent.mkdir(exist_ok=True)
    with exclusions.open("w") as stream:
        for key, ref in refs.items():
            trainer.log_row(stream, dict(input_key=key, source_ast_sha256=ref["source_ast"],
                            normalized_source_sha256=ref["source"], normalized_teacher_sha256=ref["teachers"]))


def make_prompt(tokenizer, row, retrieved, max_length, horizon):
    if retrieved["input_key"] != row["input_key"] or retrieved["id"] != row["id"]:
        raise ValueError("Retrieval is for a different input")
    examples = retrieved["examples"]
    if len(examples) > 2 or any(e["group"] == row["group"] or e["input_key"] == row["input_key"] for e in examples):
        raise ValueError("Unapproved retrieval source")
    example_blocks = ["Example from a separate Alloy model. Its names are local to that model.\n"
                      f"Declarations\n{e['context']}\nPredicate\n{e['source']}\nVerified rewrite\n{e['candidate']}"
                      for e in examples]
    target = f"New Alloy model\nDeclarations\n{row['context']}\nPredicate\n{row['source']}"
    for count in range(len(examples), -1, -1):
        user = "\n\n".join([*example_blocks[:count], target])
        messages = [dict(role="system", content=trainer.SYSTEM), dict(role="user", content=user)]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                            add_generation_prompt=True, enable_thinking=False)
        if len(ids) + horizon <= max_length:
            if examples and not count:
                raise ValueError("No retrieved example fits the registered context")
            return ids, [e["example_id"] for e in examples[:count]]
    raise ValueError("Prompt exceeds context")


def score_reward(baseline, ack, reference):
    """Strict novelty is counted once by the online oracle. Menu membership is normalized."""
    novel = 2. if ack["discovery"] else 0.
    key = ack["normalized_candidate"]
    outside = key is not None and key not in reference["menu"].values() and not reference["unresolved_menu"]
    extra = 2. if novel and outside else 0.
    ordinary = {k: baseline[k] for k in ("syntax_reward", "correctness_reward", "repeat_reward", "untyped_reward")}
    return dict(**ordinary, novelty_reward=novel, outside_menu_reward=extra,
                outside_original_menu=bool(outside), prior_occurrences=baseline["prior_occurrences"],
                repeat_scale=baseline["repeat_scale"], reward=sum(ordinary.values()) + novel + extra)


def load(args):
    receipt = read(args.base_receipt)
    base_hash = trainer.digest_file(args.base_receipt)
    for f in receipt["files"]:
        if trainer.digest_file(args.base/f["path"]) != f["sha256"]:
            raise ValueError("Official base file changed")
    model, tokenizer, info = trainer.load_model(SimpleNamespace(stage="evaluate", adapter=args.adapter,
                                               base=args.base, revision=receipt["revision"]), base_hash)
    return model, tokenizer, info, base_hash, receipt["revision"]


def train(args):
    records = list(rows(args.schedule))
    retrieval = list(rows(args.retrieval))
    refs = read(args.references)
    model, tokenizer, info, base_hash, revision = load(args)
    # PEFT's existing inference adapter uses the exact saved tensors; enable gradients
    # only on its LoRA factors. The original trainer's SFT-parent gate does not
    # apply to an explicitly requested continuation from the direct-RLVR parent.
    model.set_adapter("default")
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in n or not p.is_floating_point() for n,p in params.items()):
        raise ValueError("Unexpected continuation parameter set")
    if any(isinstance(m,torch.nn.Dropout) and m.p for m in model.modules()):
        raise ValueError("On-policy logprob replay requires zero dropout")
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr, betas=(.9,.95), weight_decay=0.)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    args.output.mkdir(parents=True, exist_ok=True)
    parent = read(args.adapter.parent/"report.json")
    initial = {n:p.detach().cpu().clone() for n,p in params.items()}
    baseline = 0.
    totals = Counter()
    with native(args, args.output/"transfer-classes") as (norm, verify, larger), ExitStack() as stack:
        oracle = ExclusionOracle(records, refs, verify, norm.normalize, larger, budget=args.samples)
        rewards = BlindRewarder(args.references.parent, set(refs), norm, 1., 1., adaptive_repeats=True)
        draws = stack.enter_context((args.output/"draws.jsonl").open("x"))
        updates = stack.enter_context((args.output/"steps.jsonl").open("x"))
        for i,(row,ret) in enumerate(zip(records,retrieval,strict=True),1):
            key = row["input_key"]
            prompt, examples = make_prompt(tokenizer,row,ret,args.max_length,args.max_new_tokens)
            seed = trainer.stable_seed(args.seed, "hybrid-rag-train", i, key)
            texts,tokens,stops,logprobs = trainer.sample(model,tokenizer,prompt,args,seed,record_probs=True)
            group = []
            for ordinal,(text,body,stopped) in enumerate(zip(texts,tokens,stops,strict=True),1):
                record = dict(id=row["id"],input_key=key,stage="training",step=i,ordinal=ordinal,
                              candidate=text,seed=seed)
                ack = oracle.score(record)
                v = verify(row,text)
                base = rewards.score(SimpleNamespace(input_key=key,row=row),text,v,0.)
                reward = score_reward(base,ack,refs[key])
                trainer.log_row(draws, {**record,**ack,**reward,"token_ids":body,"stopped":stopped,
                                       "example_ids":examples, "verification":v})
                group.append(reward["reward"])
                totals.update(draws=1,typed=int(v["typed"]),discoveries=int(ack["discovery"]),
                              outside_menu_finds=int(reward["outside_menu_reward"]>0))
            controller = rewards.finish_group()
            advantages = trainer.return_to_go(group, baseline)
            model.train()
            recomputed = []
            policy_loss = 0.
            for body, advantage in zip(tokens,advantages,strict=True):
                nll = trainer.completion_nll(model,[prompt],[body],tokenizer.pad_token_id,args.temperature).sum()
                loss = nll * advantage / len(tokens)
                loss.backward()
                policy_loss += loss.detach().item()
                recomputed.append(-nll.detach().item())
            grad = trainer.adapter_update(model,optimizer)
            if not torch.isfinite(torch.tensor(grad)):
                raise ValueError("Nonfinite LoRA gradients")
            totals.update(updates=int(grad>0))
            trainer.log_row(updates,dict(step=i,id=row["id"],input_key=key,seed=seed,
                            baseline=baseline,advantages=advantages,rewards=group,gradient_norm=grad,policy_loss=policy_loss,
                            sampled_logprobs=logprobs,replayed_logprobs=recomputed,controller=controller,
                            example_ids=examples,prompt_sha256=prompt_digest(prompt),prompt_tokens=len(prompt)))
            baseline=.9*baseline+.1*(sum(group)/len(group))
            print(f"RLVR {i}/{len(records)} {dict(totals)}",flush=True)
    del optimizer
    changed = [(p.detach().cpu().float()-initial[n].float()).norm().item() for n,p in params.items()]
    if totals["updates"] == 0 or not any(changed) or not all(torch.isfinite(torch.tensor(changed))):
        raise ValueError("Training failed to produce a finite nonzero parameter update")
    adapter = args.output/"adapter"
    model.save_pretrained(adapter,safe_serialization=True)
    adapter_hash = trainer.digest_file(adapter/"adapter_model.safetensors")
    if adapter_hash == parent["adapter_sha256"]:
        raise ValueError("Unchanged adapter")
    trainer.write_json(args.output/"report.json",dict(complete=True,stage="hybrid_rlvr",**totals,
        base_receipt_sha256=base_hash,base_revision=revision,adapter_sha256=adapter_hash,
        adapter_config_sha256=trainer.digest_file(adapter/"adapter_config.json"),parent_adapter_sha256=parent["adapter_sha256"],
        trainable_parameters=sum(p.numel() for p in params.values()),changed_tensors=sum(x>0 for x in changed),
        delta_frobenius_norm=sum(x*x for x in changed)**.5,draws_sha256=trainer.digest_file(args.output/"draws.jsonl"),
        steps_sha256=trainer.digest_file(args.output/"steps.jsonl"),**bindings(args)))


def prompt_digest(ids):
    return sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def bindings(args):
    return {f"{key}_sha256":trainer.digest_file(getattr(args,key)) for key in
            ("schedule","retrieval","references","normalizer_runtime")}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=["prepare","train","evaluate"])
    for name in ("schedule","classes","normalizer","normalizer-runtime","release","semantic-classes","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    for name in ("data","base","base-receipt","adapter","references","retrieval","stage1","menus"):
        cli.add_argument("--"+name,type=Path)
    cli.add_argument("--samples",type=int,default=8)
    cli.add_argument("--max-new-tokens",type=int,default=96)
    cli.add_argument("--max-length",type=int,default=2048)
    cli.add_argument("--seed",type=int,default=12839)
    cli.add_argument("--lr",type=float,default=1e-6)
    cli.add_argument("--temperature",type=float,default=.8)
    cli.add_argument("--empty-root-only", action="store_true",
                     help="Use 32 model draws starting from zero finds on empty source menus")
    cli.add_argument("--batch-widths",type=Path,help="Shared left-padded batch widths across retrieval arms")
    args=cli.parse_args()
    {"prepare":prepare,"train":train,"evaluate":evaluate}[args.mode](args)


def evaluate(args):
    records = list(rows(args.schedule))
    retrieval = list(rows(args.retrieval))
    refs = read(args.references)
    keys = [r["input_key"] for r in records]
    menus = {r["input_key"]:r["keys"] for r in rows(args.menus) if r["input_key"] in keys}
    if menus.keys() != set(keys):
        raise ValueError("Missing held-out menu")
    if args.empty_root_only and (args.samples != 32 or any(menus.values())):
        raise ValueError("Empty-root evaluation requires empty menus and exactly 32 draws")
    prefix_slots = 0 if args.empty_root_only else 8
    refs = {key:refs[key] for key in keys}
    model, tokenizer, _, _, _ = load(args)
    args.output.mkdir(parents=True, exist_ok=True)
    prompts = {}
    used = {}
    for row, ret in zip(records,retrieval,strict=True):
        key = row["input_key"]
        prompts[key],used[key] = make_prompt(tokenizer,row,ret,args.max_length,args.max_new_tokens)
    widths = read(args.batch_widths) if args.batch_widths else None
    if widths is not None and widths["keys"] != keys:
        raise ValueError("Paired prompt-width schedule differs from the evaluation schedule")
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops,list) else [stops]) | {tokenizer.eos_token_id}
    stops.discard(None)
    histories = {key:VerifiedFinds(args.max_new_tokens) for key in keys}

    def include_menu_aliases(key,normalized):
        for name,norm_key in menus[key].items():
            if normalized == norm_key:
                histories[key].blocked.add(tokenizer.encode(name,add_special_tokens=False))

    with native(args,args.output/"transfer-classes") as (norm, verify, larger):
        oracle = ExclusionOracle(records, refs, verify, norm.normalize, larger, budget=prefix_slots + args.samples)
        for ack in rows(args.stage1):
            key = ack["input_key"]
            if key in histories and ack["ordinal"] <= prefix_slots:
                oracle.histories[key].observe(ack)
                encoded = tokenizer.encode(ack["candidate"],add_special_tokens=False)
                histories[key].apply(ack,encoded,encoded)
                if ack["discovery"]:
                    include_menu_aliases(key,ack["normalized_candidate"])
        for key,state in oracle.histories.items():
            if state.next_ordinal != prefix_slots+1 and any(n not in state.found for n in menus[key].values()):
                raise ValueError("Stage 1 incomplete despite a nonexhausted menu")
            state.next_ordinal = prefix_slots+1
        total = 0
        with (args.output/"draws.jsonl").open("x") as draws, (args.output/"verdicts.jsonl").open("x") as verdicts:
            for ordinal in range(1,args.samples+1):
                for start in range(0,len(records),16):
                    batch = records[start:start+16]
                    seeds = [trainer.stable_seed(args.seed,"hybrid-rag-middle",r["id"],ordinal) for r in batch]
                    local = [r["input_key"] for r in batch]
                    predictions = draw_batch(model,tokenizer,[prompts[k] for k in local],
                                             [histories[k].blocked for k in local],seeds,args.max_new_tokens,
                                             args.temperature,stops, padded_width=widths["widths"][start//16] if widths else None)
                    for row,seed,(tokens,stopped,text) in zip(batch,seeds,predictions,strict=True):
                        key = row["input_key"]
                        raw = dict(id=row["id"],input_key=key,ordinal=ordinal,global_ordinal=prefix_slots+ordinal,seed=seed,
                                   candidate=text,token_ids=tokens,stopped=stopped,prior_find_count=len(histories[key].keys),
                                   example_ids=used[key],prompt_sha256=prompt_digest(prompts[key]),prompt_tokens=len(prompts[key]))
                        body = tokens[:-1] if stopped else tokens
                        if histories[key].blocked.contains(body):
                            raise ValueError("Generated a previously barred token path")
                        ack = oracle.score({**raw,"ordinal":prefix_slots+ordinal})
                        encoded = tokenizer.encode(text,add_special_tokens=False)
                        histories[key].apply(ack,body,encoded)
                        if ack["discovery"]:
                            include_menu_aliases(key,ack["normalized_candidate"])
                        trainer.log_row(draws,raw)
                        trainer.log_row(verdicts,ack)
                        total += 1
                print(f"Middle slot {ordinal}/{args.samples} complete",flush=True)
    trainer.write_json(args.output/"report.json",dict(complete=True,inputs=len(records),draws=total,
        adapter_sha256=trainer.digest_file(args.adapter/"adapter_model.safetensors"),
        draws_sha256=trainer.digest_file(args.output/"draws.jsonl"),
        ledger_sha256=trainer.digest_file(args.output/"draws.jsonl"),
        verdicts_sha256=trainer.digest_file(args.output/"verdicts.jsonl"),
        stage1_sha256=trainer.digest_file(args.stage1),menu_sha256=trainer.digest_file(args.menus),
        seed=args.seed,raw_budget=args.samples,
        batch_widths_sha256=trainer.digest_file(args.batch_widths) if args.batch_widths else None,**bindings(args)))


if __name__ == "__main__":
    main()
