"""Sampling and exact trajectory scoring for a learned contiguous token edit."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from . import vocab


@dataclass(frozen=True)
class Prompt:
    prefix: tuple
    source: tuple

    @classmethod
    def read(cls, context, source):
        formula = tuple(vocab.encode(source))
        if not formula:
            raise ValueError("Source predicate is empty")
        return cls((vocab.BOS, *vocab.encode(context), vocab.SEP), formula)

    def ids(self):
        return self.prefix + self.source + (vocab.SEP,)


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    replacement: tuple  # Includes EOS for completed trajectories.

    @classmethod
    def align(cls, source, target):
        start = 0
        while start < min(len(source), len(target)) and source[start] == target[start]:
            start += 1
        suffix = 0
        while (suffix < min(len(source), len(target)) - start
               and source[-1 - suffix] == target[-1 - suffix]):
            suffix += 1
        return cls(start, len(source) - suffix, tuple(target[start:len(target)-suffix]) + (vocab.EOS,))

    def render(self, source):
        insert = self.replacement[:-1] if self.replacement[-1:] == (vocab.EOS,) else self.replacement
        return vocab.decode(source[:self.start] + insert + source[self.end:])


def _inputs(prompts, device, edits=None):
    seqs = []
    segment_seqs = []
    mark_seqs = []
    firsts, lasts = [], []
    for i, prompt in enumerate(prompts):
        first, last = len(prompt.prefix), len(prompt.prefix) + len(prompt.source)
        ids = list(prompt.ids())
        seg = [0] * first + [1] * (last - first + 1)
        mark = [0] * len(ids)
        if edits is not None:
            edit = edits[i]
            start, end = first + edit.start, first + edit.end
            seg[first:start] = [2] * (start - first)
            seg[start:end] = [3] * (end - start)
            seg[end:last+1] = [4] * (last + 1 - end)
            mark[start] |= 1
            mark[end] |= 2
            # Last input token predicts the next token; no EOS input is needed.
            previous = edit.replacement[:-1]
            ids += list(previous)
            seg += [5] * len(previous)
            mark += [0] * len(previous)
        seqs.append(ids)
        segment_seqs.append(seg)
        mark_seqs.append(mark)
        firsts.append(first)
        lasts.append(last)
    length = max(map(len, seqs))
    def padded(rows):
        return torch.tensor([row + [0] * (length - len(row)) for row in rows], device=device)
    return (padded(seqs), padded(segment_seqs), padded(mark_seqs),
            torch.tensor(firsts, device=device), torch.tensor(lasts, device=device))


def _allowed(prompts, device):
    # Only signatures and fields declared in the context can be referenced. Local
    # binders remain available, including fresh names absent from the prompt.
    inventory = vocab.tokens()
    namespace = [i for i, token in enumerate(inventory)
                 if token[:1] in {"S", "F"} and token[1:].isdigit()]
    rows = []
    for prompt in prompts:
        allowed = [True] * len(inventory)
        absent = set(namespace).difference(prompt.ids())
        for i in (*absent, vocab.BOS, vocab.SEP, vocab.PAD):
            allowed[i] = False
        rows.append(allowed)
    return torch.tensor(rows, dtype=torch.bool, device=device)


def mixed_precision(model):
    dev = next(model.parameters()).device
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")


def trajectory_scores(model, prompts, edits, temperature=1.):
    """Returns per-example joint pointer log probability, sum of emission log
    probabilities and emission count. Uses exactly the policy used by draw()."""
    device = next(model.parameters()).device
    ids, segments, marks, first, last = _inputs(prompts, device)
    raw, _ = model.hidden(ids, segments, marks)
    starts = first + torch.tensor([edit.start for edit in edits], device=device)
    ends = first + torch.tensor([edit.end for edit in edits], device=device)
    start_lp = F.log_softmax(model.bounds(raw, first, last) / temperature, -1)
    end_lp = F.log_softmax(model.bounds(raw, first, last, starts) / temperature, -1)
    batch = torch.arange(len(edits), device=device)
    boundary_lp = start_lp[batch, starts] + end_lp[batch, ends]
    ids, segments, marks, _, _ = _inputs(prompts, device, edits)
    hidden, _ = model.hidden(ids, segments, marks)
    positions = torch.arange(ids.size(1), device=device)[None, :]
    source_mask = (positions >= first[:, None]) & (positions < last[:, None])
    lengths = torch.tensor([len(edit.replacement) for edit in edits], device=device)
    width = max(len(edit.replacement) for edit in edits)
    offsets = torch.arange(width, device=device)[None, :]
    decode_pos = (last[:, None] + offsets).clamp_max(hidden.size(1) - 1)
    dec = hidden[batch[:, None], decode_pos]
    scores = model.token_logprobs(dec, hidden, ids, source_mask, _allowed(prompts, device))
    scores = F.log_softmax(scores / temperature, dim=-1)
    labels = torch.tensor([list(e.replacement) + [vocab.EOS] * (width - len(e.replacement))
                           for e in edits], device=device)
    token_lp = scores.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return boundary_lp, token_lp.masked_fill(offsets >= lengths[:, None], 0.).sum(-1), lengths


@torch.no_grad()
def draw(model, prompt, count, max_new_tokens, temperature=1.):
    """Sample independent splice boundaries and autoregressive tokens with a KV cache."""
    if count < 1 or max_new_tokens < 1 or temperature <= 0:
        raise ValueError("Positive sample count, token budget and temperature required")
    device = next(model.parameters()).device
    limit = min(max_new_tokens, model.config.positions - len(prompt.ids()) + 1)
    if limit < 1:
        raise ValueError("Prompt exceeds model context")
    ids, seg, marks, first, last = _inputs([prompt], device)
    with mixed_precision(model):
        raw, _ = model.hidden(ids, seg, marks)
        start_pdf = (model.bounds(raw, first, last) / temperature).softmax(-1)
        starts = torch.multinomial(start_pdf, count, replacement=True)[0]
        raw = raw.expand(count, -1, -1)
        end_pdf = (model.bounds(raw, first.expand(count), last.expand(count), starts) / temperature).softmax(-1)
        ends = torch.multinomial(end_pdf, 1).squeeze(1)
        starts = (starts - first).tolist()
        ends = (ends - first).tolist()
        partial = [Edit(a, b, ()) for a, b in zip(starts, ends)]
        ids, seg, marks, first, last = _inputs([prompt] * count, device, partial)
        full_hidden, cache = model.hidden(ids, seg, marks, cache=True)
        step = full_hidden[:, -1:]
        positions = torch.arange(ids.size(1), device=device)[None, :]
        copy_mask = (positions >= first[:, None]) & (positions < last[:, None])
        allowed = _allowed([prompt] * count, device)
        emitted = []
        finished = torch.zeros(count, dtype=torch.bool, device=device)
        for index in range(limit):
            logits = model.token_logprobs(step, full_hidden, ids, copy_mask, allowed)
            tokens = torch.multinomial((logits[:, 0] / temperature).softmax(-1), 1)
            emitted.append(tokens)
            finished |= tokens[:, 0] == vocab.EOS
            if bool(finished.all()) or index == limit - 1:
                break
            step, cache = model.hidden(tokens, torch.full_like(tokens, 5), torch.zeros_like(tokens),
                                       previous=cache, cache=True)
    edits = []
    for start, end, sequence in zip(starts, ends, torch.cat(emitted, dim=1).tolist()):
        if vocab.EOS in sequence:
            sequence = sequence[:sequence.index(vocab.EOS) + 1]
        edits.append(Edit(start, end, tuple(sequence)))
    return edits


def sample_candidates(model, context, source, count=4, max_new_tokens=32, temperature=1.):
    prompt = Prompt.read(context, source)
    return [edit.render(prompt.source) for edit in draw(model, prompt, count, max_new_tokens, temperature)]


def menu_options(model, prompt, candidates):
    options, edits, seen = [], [], {prompt.source}
    for candidate in candidates:
        try:
            encoded = tuple(vocab.encode(candidate))
        except ValueError:
            continue
        if encoded in seen or not encoded:
            continue
        edit = Edit.align(prompt.source, encoded)
        if len(prompt.ids()) + len(edit.replacement) - 1 > model.config.positions:
            continue
        seen.add(encoded)
        options.append(candidate)
        edits.append(edit)
    return options, edits


def menu_logits(model, prompt, edits):
    bounds, tokens, counts = trajectory_scores(model, [prompt] * len(edits), edits)
    return bounds + tokens / counts


@torch.no_grad()
def sample_menu(model, context, source, candidates, count=4, temperature=1.):
    if temperature <= 0 or count < 1:
        raise ValueError("Positive sample count and temperature required")
    prompt = Prompt.read(context, source)
    options, edits = menu_options(model, prompt, candidates)
    if not edits:
        return []
    with mixed_precision(model):
        logits = menu_logits(model, prompt, edits)
        sampled = torch.multinomial((logits / temperature).softmax(-1), count, replacement=True).tolist()
    return [options[i] for i in sampled]
