"""Prepare masked Alloy4Fun subtree pairs and generated predicates for local training."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

try:
    from . import vocab
except ImportError:
    import vocab

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELD_OUT = {"lts", "trash"}
COMMENT = re.compile(r"/\*[\s\S]*?\*/|(?://|--)[^\r\n]*")
FORBIDDEN = re.compile(r"\b(?:open|fact|var|enum|module)\b")


def digest(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def family(problem):
    return re.split(r"New|Old|_v\d|_fol|_rl|_ltl", problem)[0]


def save(path, data):
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(data)
    os.replace(part, path)


class Exporter:
    def __init__(self, root, classes, log):
        jars = str(root / "lib/*")
        subprocess.run(["javac", "-cp", jars, "-d", str(classes), str(HERE / "DatasetExporter.java")], check=True)
        self.proc = subprocess.Popen(
            ["java", "-Xmx768m", "-Dorg.slf4j.simpleLogger.defaultLogLevel=error",
             "-Djava.io.tmpdir=" + str(classes), "-cp", str(classes) + os.pathsep + jars, "DatasetExporter"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)

    def query(self, **req):
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        answer = self.proc.stdout.readline()
        if not answer:
            raise RuntimeError(f"dataset worker exited with {self.proc.poll()}")
        return json.loads(answer)

    def close(self):
        self.proc.stdin.close()
        status = self.proc.wait()
        if status:
            raise RuntimeError(f"dataset worker exited with {status}")


def schema_and_evidence(root, side):
    source = Path(side["source"])
    text = (root / "classified-data" / source).read_bytes()
    clean = COMMENT.sub(" ", text.decode("utf-8-sig"))
    if FORBIDDEN.search(clean):
        raise ValueError("non-self-contained or temporal context")
    first = re.search(r"\bpred\b", clean)
    if not first or re.search(r"\b(?:sig|fun)\b", clean[first.start():]):
        raise ValueError("interleaved definition")
    context = " ".join(vocab.lex(clean[:first.start()]))
    if "sig" not in context.split():
        raise ValueError("missing signature")
    # Historical index is a locator. Verify the indexed body's tokens actually
    # occur as a predicate body in the cited raw student/oracle input.
    raw = list(vocab.lex(clean))
    needle = ["{", *vocab.lex(side["body"]), "}"]
    if not any(raw[i:i+len(needle)] == needle for i, t in enumerate(raw) if t == "{"):
        raise ValueError("raw body mismatch")
    return context, {"file": str(Path("classified-data") / source), "sha256": digest(text),
                     "predicate": side["name"], "kind": side["kind"]}


def alpha_key(text):
    """Canonicalize slot IDs by first occurrence within each namespace."""
    maps = defaultdict(dict)
    normal = []
    for tok in vocab.lex(text):
        if re.fullmatch(r"[SFV][0-9]+", tok):
            slot = maps[tok[0]]
            tok = tok[0] + str(slot.setdefault(tok, len(slot)))
        normal.append(tok)
    return " ".join(normal)


def keys(context, a, b):
    return tuple(alpha_key(context + " " + expr) for expr in (a,b))


def generate(row, seed, case):
    """Compose a new Boolean predicate with a typed nonemptiness guard."""
    rng = random.Random(seed)
    context, p = row["context"], row["source"]
    atoms = sorted(set(t for t in vocab.lex(context) if re.fullmatch(r"[FS][0-9]+", t)))
    guard = "(some " + rng.choice(atoms) + ")"
    if case == 0:
        source, target = f"({guard} implies {p})", f"((not {guard}) or {p})"
    elif case == 1:
        source, target = f"({p} and {guard})", f"(not ((not {p}) or (not {guard})))"
    elif case == 2:
        source, target = f"({p} or {guard})", f"(not ((not {p}) and (not {guard})))"
    else:
        source, target = f"({p} iff {guard})", f"(({p} implies {guard}) and ({guard} implies {p}))"
    # Renaming is a simultaneous bijection in each namespace. This exposes the
    # full capacity without admitting aliases into a different data split.
    mapping = {}
    for prefix, capacity in (("S",128),("F",128),("V",256)):
        names = sorted(set(re.findall(r"\b" + prefix + r"[0-9]+\b", context+" "+source+" "+target)))
        mapping.update(zip(names, (prefix+str(i) for i in rng.sample(range(capacity),len(names)))))
    def rename(s):
        return re.sub(r"\b[SFV][0-9]+\b", lambda m:mapping[m.group()], s)
    return dict(context=rename(context), source=rename(source), target=rename(target),
                bindings=[{k:rename(v) for k,v in b.items()} for b in row.get("bindings",[])],
                parent_id=row["id"], template=["implication","conjunction","disjunction","biconditional"][case])


def build(args, worker):
    index = args.root / "alloy4fun-augmented/correct_ast_diff_canonical_equiv.json"
    indexed = json.loads(index.read_text())["pairs"]
    by_group = defaultdict(dict)
    historic = defaultdict(list)
    for pair in indexed:
        group = pair["questionSet"] + "/" + pair["invariantId"]
        for k in ("left", "right"):
            side = pair[k]
            by_group[group][side["name"]] = side
        historic[group].append((pair["left"]["name"], pair["right"]["name"]))
    records, skips = [], Counter()
    seen_all = set()
    split_seen = defaultdict(set)

    def add(row):
        context, a, b = row["context"], row["source"], row["target"]
        try:
            for s in (context, a, b):
                if list(vocab.lex(s)) != list(vocab.lex(vocab.decode(vocab.encode(s)))):
                    raise ValueError("lexical roundtrip")
        except ValueError:
            skips["vocab"] += 1
            return False
        ka,kb = keys(context, a, b)
        key = (ka,kb)
        other = "test" if row["split"]=="train" else "train"
        if ka == kb or key in seen_all or ka in split_seen[other] or kb in split_seen[other]:
            skips["duplicateOrSplitOverlap"] += 1
            return False
        seen_all.add(key)
        split_seen[row["split"]].update((ka,kb))
        row["id"] = digest("\n".join((row["origin"],row["group"],*key)))[:24]
        records.append(row)
        return True

    for group, items in sorted(by_group.items()):
        fam = family(group.split("/")[0])
        split = "test" if fam in HELD_OUT else "train"
        common = dict(group=group, family=fam, split=split, origin="alloy4fun")
        roots = {}
        for _, side in sorted(items.items(), key=lambda kv:digest(group+kv[0]))[:args.bodies_per_group]:
            try:
                schema, evidence = schema_and_evidence(args.root,side)
            except (OSError, ValueError) as exc:
                skips[str(exc)] += 1
                continue
            result = worker.query(context=schema, body=side["body"])
            if "error" in result:
                skips["unsupported input"] += 1
                continue
            skips.update(result["skips"])
            if "root" in result:
                roots[side["name"]] = (schema, result["context"], result["root"], evidence)
            for pair in result["rows"]:
                add(dict(**common, **pair, provenance=evidence, supervision="algebraic"))
        # Historical canonical ties are potential labels. Recheck distinct
        # endpoints in the *same* schema using SAT before exposing them to SFT.
        accepted = 0
        rejected = set()
        for left,right in sorted(historic[group], key=lambda x:digest(group+str(x))):
            if accepted>=args.historical_per_group:
                break
            if left not in roots or right not in roots:
                continue
            schema, masked, a, ev1 = roots[left]
            sch2, _, b, ev2 = roots[right]
            if schema!=sch2 or a==b or (a,b) in rejected:
                continue
            key = keys(masked,a,b)
            if key[0]==key[1] or key in seen_all:
                continue
            result = worker.query(context=schema, checkPair=True, source=a,target=b)
            if not result.get("passed"):
                skips["historical SAT counterexample or unsupported check"] += 1
                rejected.add((a,b))
                continue
            accepted += add(dict(**common, context=masked,source=a,target=b,subtree="root",
                                 bindings=[],provenance=ev1,target_provenance=ev2,
                                 supervision="canonical-pair-sat4j-scope3"))
    natural = records.copy()
    for row in natural:
        seed = int(digest(str(args.seed)+row["id"])[:16],16)
        data = generate(row, seed, seed%4)
        add(dict(**data, origin="synthetic", group=row["group"],family=row["family"],split=row["split"],
                 supervision="algebraic",subtree="generated"))
    if not all(any(r["split"]==s and r["origin"]==o for r in records)
               for s in ("test","train") for o in ("alloy4fun","synthetic")):
        raise ValueError("empty split/origin")
    assert split_seen["train"].isdisjoint(split_seen["test"])
    random.Random(args.seed).shuffle(records)
    return records, {"skips":dict(skips),"historical_index_sha256":digest(index.read_bytes()),
                     "historical_index_pairs":len(indexed)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--scratch",type=Path)
    parser.add_argument("--bodies-per-group",type=int,default=25)
    parser.add_argument("--historical-per-group",type=int,default=2)
    parser.add_argument("--seed",type=int,default=2801)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    outfile=args.output/"examples.jsonl"
    if outfile.exists(): raise FileExistsError(outfile)
    terminal_count=vocab.check_inventory(args.root/"lib/alloy.jar")
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp, (args.output/"exporter.log").open("w") as log:
        worker=Exporter(args.root,Path(tmp),log)
        try: rows,summary=build(args,worker)
        finally: worker.close()
    save(outfile, "".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    counts=Counter((r["split"],r["origin"],r["supervision"]) for r in rows)
    summary.update(total=len(rows),counts={"/".join(k):v for k,v in sorted(counts.items())},
                   families=dict(sorted(Counter(r["family"] for r in rows).items())),
                   natural_open=sum(bool(r["bindings"]) for r in rows if r["origin"]=="alloy4fun"),
                   natural_nonroot=sum(r["subtree"]!="root" for r in rows if r["origin"]=="alloy4fun"),
                   seed=args.seed,bodies_per_group=args.bodies_per_group,historical_per_group=args.historical_per_group,
                   sha256=digest(outfile.read_bytes()),jar_sha256=digest((args.root/"lib/alloy.jar").read_bytes()),
                   held_out_families=sorted(HELD_OUT),parser_terminals=terminal_count,vocabulary=len(vocab.tokens()),
                   token_slots={"signature":128,"field":128,"local":256})
    save(args.output/"summary.json",json.dumps(summary,sort_keys=True,indent=2)+"\n")
    print(json.dumps(summary,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
