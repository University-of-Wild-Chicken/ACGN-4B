"""On-policy sampling and gradient replay under the same within-group completion masks."""

import math
import random

import torch

from audit_pivot32 import require
from rl.equality_explorer.exclusion_decode import CompletionHistory, forbidden
from rl.equality_explorer.hybrid_neural import make_prompt
from symmetric_rlvr import completion_logits, rloo


def training_prompt(tokenizer, index, row, horizon=96, context=2048):
    """Retrieve on the original input. A rejection is optional ReST conditioning only."""
    examples = index.search(row)
    retrieved = dict(id=row["id"], input_key=row["input_key"], examples=examples)
    if row.get("rejected_attempt") is not None:
        source = (
            row["source"]
            + "\n\nCanDis already recognizes this previous attempt:\n"
            + row["rejected_attempt"]
            + "\nReturn a different predicate equivalent to the original."
        )
        row = {**row, "source": source}
    tokens, shown = make_prompt(tokenizer, row, retrieved, context, horizon)
    require(shown, "No eligible training-only BM25 demonstration")
    return tokens, shown


def blocked(history, prefix, stops, horizon):
    node = history.root
    for token in prefix:
        node = node.children.get(token)
        if node is None:
            return []
    return sorted(forbidden(node, stops, len(prefix) == horizon - 1))


def replay_masks(paths, stops, horizon):
    """Independently reconstruct sparse [position, forbidden IDs] receipts in rollout order."""
    history = CompletionHistory(horizon)
    result = []
    for path in paths:
        require(
            0 < len(path) <= horizon
            and (path[-1] in stops or len(path) == horizon)
            and not set(path[:-1]).intersection(stops),
            "Invalid stop or cap",
        )
        masks = []
        for pos, token in enumerate(path):
            mask = blocked(history, path[:pos], stops, horizon)
            require(token not in mask, "Repeated completion path")
            if mask:
                masks.append([pos, mask])
        history.add(path[:-1] if path[-1] in stops else path)
        result.append(masks)
    return result


class GroupSampler:
    """Draw in parallel except for ties at a terminal.

    A lower-index body can veto a token only at the step it *finishes*: an
    equal prefix ending in any EOS, or the same final token at the cap.
    At each step resolve these conflicts left to right using that row's
    original uniform variate under the masked CDF. No retries or extra draws.
    """

    def __init__(self, seeds, width, horizon, stops, temperature, device):
        self.width, self.horizon, self.stops, self.temperature = width, horizon, set(stops), temperature
        self.step = 0
        self.paths = [[] for _ in seeds]
        self.histories = [CompletionHistory(horizon) for _ in seeds]
        self.masks = [[] for _ in seeds]
        rngs = [random.Random(seed) for seed in seeds]
        self.uniforms = torch.tensor(
            [[rng.random() for _ in range(horizon)] for rng in rngs], device=device, dtype=torch.float64
        )

    def sample(self, scores, uniforms):
        cumulative = (scores / self.temperature).softmax(dim=-1).cumsum(dim=-1, dtype=torch.float64)
        threshold = uniforms * cumulative[:, -1:]
        return torch.searchsorted(cumulative, threshold.contiguous(), right=True).flatten().tolist()

    def __call__(self, input_ids, scores):
        step = self.step
        require(
            input_ids.shape == (len(self.paths), self.width + step)
            and scores.shape[0] == len(self.paths)
            and step < self.horizon,
            "Unexpected decoder step",
        )
        uniforms = self.uniforms[:, step : step + 1]
        selected = self.sample(scores, uniforms)
        for i, path in enumerate(self.paths):
            if path and path[-1] in self.stops:
                selected[i] = path[-1]  # HF's loop will pad this finished row.
                continue
            mask = blocked(self.histories[i], path, self.stops, self.horizon)
            if mask:
                self.masks[i].append([step, mask])
                scores[i, mask] = -torch.inf
                selected[i] = self.sample(scores[i : i + 1], uniforms[i : i + 1])[0]
            token = selected[i]
            require(0 <= token < scores.shape[1] and token not in mask, "No legal sampled token")
            path.append(token)
            if token in self.stops or len(path) == self.horizon:
                body = path[:-1] if token in self.stops else path
                for later in self.histories[i + 1 :]:
                    later.add(body)
        self.step += 1
        return scores.fill_(-torch.inf).scatter_(
            1, torch.tensor(selected, device=scores.device)[:, None], 0.0
        )


@torch.inference_mode()
def sample_group(model, tokenizer, prompt, seeds, stops, settings):
    from transformers import GenerationConfig, LogitsProcessorList

    device = model.get_input_embeddings().weight.device
    horizon = settings["max_new_tokens"]
    width = min(settings["max_length"] - horizon, len(prompt) + settings["pivot_reserve"])
    require(width >= len(prompt), "Prompt exceeds registered context")
    ids = torch.full((len(seeds), width), tokenizer.pad_token_id, device=device, dtype=torch.long)
    ids[:, -len(prompt) :] = torch.tensor(prompt, device=device)
    attention = torch.zeros_like(ids)
    attention[:, -len(prompt) :] = 1
    sampler = GroupSampler(seeds, width, horizon, stops, settings["temperature"], device)
    config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=horizon,
        eos_token_id=sorted(stops),
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
        disable_compile=True,
    )
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model.generate(
            input_ids=ids,
            attention_mask=attention,
            generation_config=config,
            logits_processor=LogitsProcessorList([sampler]),
        )
    texts, stopped = [], []
    for seq, path in zip(out[:, width:].tolist(), sampler.paths, strict=True):
        require(seq[: len(path)] == path, "Decoder changed the sampled path")
        stopped.append(path[-1] in stops)
        body = path[:-1] if stopped[-1] else path
        texts.append(
            tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False).strip()
        )
    masks = replay_masks(sampler.paths, stops, horizon)
    require(sampler.masks == masks, "Sampler and independent sequential mask replay disagree")
    return texts, sampler.paths, stopped, masks


def advantages(scores):
    raw = rloo([item["reward"] for item in scores])
    final = []
    for item, value in zip(scores, raw, strict=True):
        require(math.isfinite(value), "Nonfinite advantage")
        if item["can_reinforce"]:
            v = item["verification"]
            require(
                item["eligible"]
                and not item["blocked"]
                and v["typed"]
                and v["accepted"]
                and not v["counterexample"]
                and not item["pooled_stress_veto"],
                "Rejected completion cannot receive positive advantage",
            )
        final.append(value if item["can_reinforce"] else min(value, 0.0))
    return raw, final


def masked_objective(logits, reference, labels, masks, advantage, beta, temperature):
    """Policy gradient plus exact forward KL on the identical legal support at each position."""
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    active = logits.to(dtype) / temperature
    frozen = reference.detach().to(dtype) / temperature
    if masks:
        rows, cols = zip(*((i, t) for i, tokens in masks for t in tokens), strict=True)
        active[rows, cols] = -torch.inf
        frozen[rows, cols] = -torch.inf
    lp = torch.log_softmax(active, dim=-1)
    lq = torch.log_softmax(frozen, dim=-1)
    selected = lp.gather(-1, labels.reshape(-1, 1)).sum()
    delta = lp - lq
    if masks:
        delta[rows, cols] = 0.0  # Zero mass, so the undefined log ratio contributes exactly zero.
    p = lp.exp()
    kl = (p * delta + (lq.exp() - p)).sum()
    return -advantage * selected + beta * kl, selected, kl


def replay(model, prompt, path, masks, advantage, beta, temperature, divisor):
    with torch.no_grad(), model.disable_adapter():
        reference = completion_logits(model, prompt, path)
    logits = completion_logits(model, prompt, path)
    labels = torch.tensor(path, device=logits.device)
    values = masked_objective(logits, reference, labels, masks, advantage, beta, temperature)
    (values[0] / divisor).backward()
    values = [float(x.detach()) for x in values]
    require(all(math.isfinite(v) for v in values), "Nonfinite gradient replay objective")
    return values
