"""Completion-only QLoRA SFT and verifier-rewarded open Alloy generation."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from .train import stable_seed


SYSTEM = ("Rewrite the supplied Alloy predicate to a different, logically equivalent predicate "
          "in the supplied declarations. Return only the rewritten Alloy predicate body.")
ATTENTION_MLP = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def digest_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    part.replace(path)


def log_row(stream, data):
    stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


def prompt_tokens(tokenizer, row):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Declarations\n{row['context']}\n\nPredicate\n{row['source']}"}]
    return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                         add_generation_prompt=True, enable_thinking=False)


def load_model(args, base_receipt_sha):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA device supporting BF16 is required")
    config = AutoConfig.from_pretrained(args.base, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    if config.model_type != "qwen3_5":
        raise ValueError(f"Expected the Qwen3.5 checkpoint, received {config.model_type!r}")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        args.base, config=config.text_config, local_files_only=True, quantization_config=quant,
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", output_loading_info=True)
    if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise ValueError(f"Could not restore the complete language model: {loading}")
    if not model.is_loaded_in_4bit:
        raise ValueError("Base was not loaded in four bits")
    quantized = [name for name, module in model.named_modules() if type(module).__name__ == "Linear4bit"]
    if not quantized:
        raise RuntimeError("Expected quantized language-model projections")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.get_input_embeddings().to(dtype=torch.bfloat16)
    if getattr(args, "adapter", None):
        adapter_path = args.adapter.resolve()
        parent = json.loads((adapter_path.parent / "report.json").read_text())
        if not parent.get("complete") or parent["adapter_sha256"] != digest_file(adapter_path/"adapter_model.safetensors"):
            raise ValueError("The supplied adapter differs from its completed stage report")
        if (parent["base_revision"] != args.revision or parent["base_receipt_sha256"] != base_receipt_sha
                or parent["adapter_config_sha256"] != digest_file(adapter_path/"adapter_config.json")):
            raise ValueError("Adapter base identity differs")
        if args.stage == "rl" and parent["stage"] != "sft":
            raise ValueError("RLVR requires a completed SFT adapter")
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=args.stage == "rl",
                                          local_files_only=True)
    elif args.stage in ("sft", "rl"):
        config = LoraConfig(r=args.rank, lora_alpha=2*args.rank, lora_dropout=0.,
                            target_modules=list(ATTENTION_MLP), bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
    matched = sorted(name for name, module in model.named_modules() if hasattr(module, "lora_A"))
    if args.stage != "evaluate":
        if not matched or any("lora_" not in n for n, p in model.named_parameters() if p.requires_grad):
            raise RuntimeError("Only LoRA adapters may be trained")
    device = model.get_input_embeddings().weight.device
    if device.type != "cuda":
        raise RuntimeError("Expected GPU language-model embeddings")
    return model, tokenizer, dict(
        quantization="bitsandbytes NF4, double quantization, BF16 compute",
        quantized_linears=len(quantized), adapter_targets=dict(Counter(n.rsplit(".",1)[-1] for n in matched)),
        adapter_target_names=matched, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        eos_token_id=tokenizer.eos_token_id, device=torch.cuda.get_device_name(device))


def completion_nll(model, prompts, completions, pad_token, temperature=1.):
    """One NLL per emitted token, ignoring prompt and right padding in every row."""
    if not prompts or len(prompts) != len(completions) or any(not ids for ids in (*prompts, *completions)):
        raise ValueError("Each prompt requires at least one emitted token")
    device = model.get_input_embeddings().weight.device
    width = max(len(p) + len(c) for p,c in zip(prompts,completions))
    first = min(len(prompt) for prompt in prompts) - 1
    input_ids = torch.full((len(prompts), width), pad_token, dtype=torch.long, device=device)
    mask = torch.zeros_like(input_ids)
    labels = torch.full((len(prompts), width - first - 1), -100, dtype=torch.long, device=device)
    for i, (p,c) in enumerate(zip(prompts,completions)):
        sequence = torch.tensor(p+c, dtype=torch.long, device=device)
        input_ids[i,:len(sequence)] = sequence
        mask[i,:len(sequence)] = 1
        offset = len(p) - first - 1
        labels[i,offset:offset+len(c)] = sequence[len(p):]
    positions = torch.arange(first,width-1,device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type=="cuda"):
        logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False, logits_to_keep=positions).logits
    loss = F.cross_entropy((logits.float()/temperature).flatten(0,1), labels.flatten(), reduction="none")
    return loss.reshape(labels.shape)


def adapter_update(model, optimizer):
    norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.,
                                          error_if_nonfinite=True).item()
    if norm > 0:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm


def train_sft(args, model, tokenizer, stream):
    from .qlora_oracle import sft_rows

    rows = sft_rows(args.data, args.steps * args.batch, seed=args.seed)
    if len(rows) != args.steps * args.batch or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Incomplete or duplicated SFT sample")
    examples = []
    for row in rows:
        p = prompt_tokens(tokenizer,row)
        c = tokenizer.encode(row["target"],add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(p) + len(c) > args.max_length:
            raise ValueError(f"SFT example {row['id']} needs {len(p)+len(c)} tokens")
        examples.append((p,c))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,
                                  betas=(.9,.95),weight_decay=0.)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    history = []
    norms = []
    for i in range(0,len(rows),args.batch):
        group = examples[i:i+args.batch]
        ntokens = sum(len(c) for p,c in group)
        total = 0.
        for j in range(0,len(group),args.microbatch):
            chunk = group[j:j+args.microbatch]
            prompts, targets = zip(*chunk)
            loss = completion_nll(model,prompts,targets,tokenizer.pad_token_id).sum()/ntokens
            loss.backward()
            total += loss.detach().item()
        norm = adapter_update(model,optimizer)
        history.append(total)
        norms.append(norm)
        step = len(history)
        log_row(stream,dict(step=step, ids=[r["id"] for r in rows[i:i+args.batch]], target_tokens=ntokens,
                            completion_token_nll=total,gradient_norm=norm))
        if step == 1 or step % 25 == 0:
            print(f"SFT {step}/{args.steps} completion NLL {total:.4f}",flush=True)
    return dict(updates=sum(v > 0 for v in norms), samples=len(rows),
                origin_counts=dict(Counter(r["origin"] for r in rows)),
                target_tokens=sum(len(c) for p,c in examples),max_sequence=max(len(p)+len(c) for p,c in examples),
                first_16_mean_nll=sum(history[:16])/len(history[:16]),
                final_16_mean_nll=sum(history[-16:])/len(history[-16:]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("sft","rl","evaluate"))
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--revision",required=True)
    cli.add_argument("--base-receipt",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--data",type=Path)
    initialization = cli.add_mutually_exclusive_group()
    initialization.add_argument("--adapter",type=Path)
    initialization.add_argument("--from-base",action="store_true",
                                help="Start RLVR with a new LoRA adapter on the untuned base")
    cli.add_argument("--cohort",type=Path)
    cli.add_argument("--normalizer",type=Path)
    cli.add_argument("--semantic-classes",type=Path)
    cli.add_argument("--classes",type=Path)
    cli.add_argument("--release",type=Path)
    cli.add_argument("--steps",type=int)
    cli.add_argument("--batch",type=int,default=4)
    cli.add_argument("--microbatch",type=int,default=2)
    cli.add_argument("--samples",type=int,default=8)
    cli.add_argument("--rank",type=int,default=16)
    cli.add_argument("--lr",type=float)
    cli.add_argument("--temperature",type=float,default=.8)
    cli.add_argument("--max-new-tokens",type=int,default=96)
    cli.add_argument("--max-length",type=int,default=2048)
    cli.add_argument("--seed",type=int,default=7493)
    args = cli.parse_args()
    if args.stage == "rl" and not all((args.adapter or args.from_base, args.cohort,args.classes,args.release)):
        cli.error("RLVR requires --adapter or --from-base, plus --cohort, --classes and --release")
    if args.from_base and args.stage != "rl":
        cli.error("--from-base selects direct RLVR initialization")
    if args.stage != "rl" and not args.data:
        cli.error("SFT and evaluation require --data")
    if args.stage == "sft" and args.adapter:
        cli.error("The SFT stage starts from the base")
    if args.steps is None:
        args.steps = 256 if args.stage == "sft" else 64
    if args.lr is None:
        args.lr = 1e-4 if args.stage == "sft" else 1e-6
    if min(args.steps,args.batch,args.samples,args.microbatch,args.max_length,args.rank,args.max_new_tokens)<1:
        cli.error("Expected positive step and token budgets")
    if not (0 < args.temperature and 0 < args.lr and math.isfinite(args.temperature) and math.isfinite(args.lr)):
        cli.error("Expected a finite positive learning rate and temperature")
    args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    started = time.monotonic()
    receipt = json.loads(args.base_receipt.read_text())
    if receipt["revision"] != args.revision or receipt["repository"] != "Qwen/Qwen3.5-4B":
        raise ValueError("Base model receipt has a different revision or model identifier")
    for item in receipt["files"]:
        if digest_file(args.base/item["path"]) != item["sha256"]:
            raise ValueError(f"Official checkpoint file changed: {item['path']}")
    base_receipt_sha = digest_file(args.base_receipt)
    model,tokenizer,info = load_model(args, base_receipt_sha)
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("Missing tokenizer stop or padding token")
    from importlib.metadata import version
    report = dict(stage=args.stage,complete=False,base_revision=args.revision,base_receipt_sha256=base_receipt_sha,
                  base_config_sha256=digest_file(args.base/"config.json"),
                  settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, runtime={p:version(p) for p in
                  ("torch","transformers","bitsandbytes","peft")},info=info,trainer_sha256=digest_file(Path(__file__)))
    if args.adapter:
        report["parent_adapter_sha256"]=digest_file(args.adapter/"adapter_model.safetensors")
    if args.data:
        report["dataset_sha256"]=digest_file(args.data)
    write_json(args.output/"report.json",report)
    log_name = "candidates.jsonl" if args.stage=="evaluate" else "training.jsonl"
    with (args.output/log_name).open("x") as stream:
        result = {"sft":train_sft,"rl":train_rl,"evaluate":evaluate}[args.stage](args,model,tokenizer,stream)
    if args.stage!="evaluate":
        adapter_path = args.output/"adapter"
        model.save_pretrained(adapter_path,safe_serialization=True)
        report["adapter_sha256"]=digest_file(adapter_path/"adapter_model.safetensors")
        report["adapter_config_sha256"]=digest_file(adapter_path/"adapter_config.json")
    report.update(result,complete=True,seconds=time.monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  ledger_sha256=digest_file(args.output/log_name))
    write_json(args.output/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("settings","info")}),flush=True)


def return_to_go(rewards, baseline):
    total = 0.
    result = []
    for reward in reversed(rewards):
        total += reward - baseline
        result.append(total)
    return result[::-1]


@torch.no_grad()
def sample(model, tokenizer, prompt, args, seed, *, record_probs):
    from transformers import GenerationConfig
    if len(prompt) + args.max_new_tokens > args.max_length:
        raise ValueError("Prompt and output horizon exceed the declared training context")
    model.eval()
    torch.manual_seed(seed)
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([prompt],device=device)
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos,list) else [eos])
    stop.discard(None)
    stop.add(tokenizer.eos_token_id)
    opts = dict(max_new_tokens=args.max_new_tokens, do_sample=True, num_beams=1, top_k=0, top_p=1.,
                typical_p=1., min_p=0., repetition_penalty=1., temperature=args.temperature,
                num_return_sequences=args.samples, eos_token_id=sorted(stop), pad_token_id=tokenizer.pad_token_id,
                use_cache=True, disable_compile=True, return_dict_in_generate=True, output_scores=record_probs)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        generated = model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=GenerationConfig(),
                                   **opts)
    sampled = generated.sequences[:,len(prompt):]
    token_ids = []
    texts = []
    stopped = []
    for row in sampled.tolist():
        end = next((j for j,t in enumerate(row) if t in stop),len(row))
        stopped.append(end < len(row))
        token_ids.append(row[:end+1])
        texts.append(tokenizer.decode(row[:end],skip_special_tokens=False,clean_up_tokenization_spaces=False).strip())
    logprob_sums = None
    if record_probs:
        # These are the actual post-temperature scores HF passed to multinomial.
        lengths = torch.tensor([len(row) for row in token_ids],device=device)
        sums = torch.zeros(len(token_ids),dtype=torch.float32,device=device)
        for j,scores in enumerate(generated.scores):
            chosen = sampled[:,j:j+1]
            lp = F.log_softmax(scores.float(),dim=-1).gather(1,chosen).squeeze(1)
            sums += torch.where(lengths>j,lp,0.)
        logprob_sums = sums.tolist()
    return texts,token_ids,stopped,logprob_sums


def train_rl(args,model,tokenizer,stream):
    from .qlora_oracle import TrainingOracle, training_records
    rows = training_records(args.cohort,args.steps,seed=args.seed)
    baseline = 0.
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,
                                  betas=(.9,.95),weight_decay=0.)
    if any(isinstance(module, torch.nn.Dropout) and module.p for module in model.modules()):
        raise ValueError("RLVR replay requires dropout-free weights")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    counts = Counter()
    with TrainingOracle(args.cohort, args.classes, args.release, args.normalizer, args.semantic_classes) as oracle:
        for i,row in enumerate(rows,1):
            prompt = prompt_tokens(tokenizer,row)
            seed = stable_seed(args.seed,"qlora-rlvr",i,row["id"])
            texts,tokens,stopped,sampled_logprobs = sample(model,tokenizer,prompt,args,seed,record_probs=True)
            scores,metrics = oracle.score_group(row,texts)
            rewards = [item["reward"] for item in scores]
            advantages = return_to_go(rewards,baseline)
            policy_loss = 0.
            recomputed = []
            # sample() uses eval mode with the generation cache. During replay
            # training mode activates layer checkpointing for the same policy.
            model.train()
            for j in range(0,len(tokens),args.microbatch):
                chunk = tokens[j:j+args.microbatch]
                nll = completion_nll(model,[prompt]*len(chunk),chunk,tokenizer.pad_token_id,args.temperature).sum(1)
                weights = nll.new_tensor(advantages[j:j+len(chunk)])
                loss = (nll * weights).sum()/len(tokens)
                loss.backward()
                policy_loss += loss.detach().item()
                recomputed.extend((-nll.detach()).tolist())
            norm = adapter_update(model,optimizer)
            counts["updates"] += int(norm>0)
            for score in scores:
                counts["draws"] += 1
                counts["typed"] += int(score["verification"]["typed"])
                counts["verified"] += int(score["training_reward"]["strict_accepted"])
                counts["discoveries"] += int(score["training_reward"]["novelty_reward"]>0)
            log_row(stream,dict(step=i,id=row["id"],input_key=row["input_key"],seed=seed, baseline=baseline,
                                rewards=rewards,advantages=advantages,policy_loss=policy_loss,gradient_norm=norm,
                                token_ids=tokens,stopped=stopped,sampled_logprob_sums=sampled_logprobs,
                                replayed_logprob_sums=recomputed,scores=scores,controller=metrics))
            baseline = .9*baseline + .1*sum(rewards)/len(rewards)
            if i==1 or i%8==0:
                print(f"RLVR {i}/{len(rows)} {dict(counts)}",flush=True)
    return dict(counts)


def evaluate(args,model,tokenizer,stream):
    from .qlora_oracle import heldout_records

    rows = heldout_records(args.data,args.steps,seed=args.seed)
    stops = 0
    for i,row in enumerate(rows,1):
        seed = stable_seed(args.seed,"qlora-heldout",row["id"])
        texts,tokens,stopped,_ = sample(model,tokenizer,prompt_tokens(tokenizer,row),args,seed,record_probs=False)
        stops += sum(stopped)
        log_row(stream,dict(id=row["id"],input_key=row["input_key"],seed=seed,candidates=texts,token_ids=tokens,
                            stopped=stopped))
        if i==1 or i%16==0:
            print(f"Sampled {i}/{len(rows)} held-out groups",flush=True)
    return dict(inputs=len(rows),draws=len(rows)*args.samples,eos_terminated=stops)


if __name__=="__main__":
    main()
