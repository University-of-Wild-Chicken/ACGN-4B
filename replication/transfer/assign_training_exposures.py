"""Assign each frozen example four other training predicates using source features alone."""
from collections import Counter, defaultdict
from transformers import AutoTokenizer
from training_bindings import *
from rl.equality_explorer import rewrite_retrieval as retrieval

SEED=315407
def main():
    entries=list(read_rows(BANK))
    if not entries:
        raise ValueError("The verified training bank is empty")
    index=RewriteIndex(entries)
    bank_inputs=set(index.examples)
    embargo={r['input_key'] for r in read_rows(EMBARGO)}
    data=list(read_rows(DATA))
    test=[r for r in data if r['split']!='train']
    test_shapes={alpha_key(r['source']) for r in test}
    test_groups={r['group'] for r in test}
    unavailable=bank_inputs | embargo | {contextual_key(r) for r in test}
    groups=defaultdict(list)
    seen=set()
    for r in sorted(data,key=lambda q:q['id']):
        k=contextual_key(r)
        if r['split']!='train' or r['group'] in test_groups or k in unavailable|seen or alpha_key(r['source']) in test_shapes:
            continue
        if not mutation_menu(r['context'],r['source']):
            continue
        seen.add(k)
        groups[r['group']].append(dict(input_key=k,**{f:r[f] for f in ('context','source','id','group','split','origin')}))
    # Include up to three randomly ordered predicates per training group. All
    # choices and subsequent workload balancing are independent of verifier outcomes.
    panel={}
    for group,rs in sorted(groups.items()):
        for q in sorted(rs,key=lambda q:stable_seed(SEED,'panel',q['input_key']))[:3]:
            panel[q['input_key']]=q
    tok=AutoTokenizer.from_pretrained(args.base,local_files_only=True)
    matches=defaultdict(list)
    anchors={}
    for k,q in panel.items():
        ranked=index.ranked_sources(q)
        chosen=index.select_sources(ranked)
        if len(chosen)!=2: continue
        anchor,second=chosen
        anchors[k]=anchor
        for source,score in ranked:
            sample=next(iter(index.examples[source].values()))
            if sample['group']==anchor['group'] or index.source_shapes[source]==index.source_shapes[anchor['input_key']]:
                continue
            matches[source].append((score/second['retrieval_score'],score,k))
    exposures=[]
    loads=Counter()
    used_queries=set()
    for row in sorted(entries,key=lambda e:stable_seed(SEED,'order',e['example_id'])):
        source=row['input_key']
        candidates=sorted(matches[source],key=lambda a:(-a[0],-a[1],a[2]))
        picked_groups=set();picked_shapes=set()
        for i in range(4):
            valid=[t for t in candidates if panel[t[2]]['group'] not in picked_groups and alpha_key(panel[t[2]]['source']) not in picked_shapes]
            # Within the best eight remaining query matches, prefer the least-used
            # query, then stronger structural relevance. Four distinct target groups.
            for ratio,score,k in sorted(valid[:8],key=lambda t:(loads[t[2]],-t[0],-t[1],t[2])):
                q=panel[k];pair=[anchors[k],row]
                ret=dict(id=q['id'],input_key=k,examples=pair)
                tokens,ids=net.make_prompt(tok,q,ret,2048,96)
                if ids==[a['example_id'] for a in pair]:
                    break
            else:
                raise ValueError(f'No two-slot matching query for {source} fold {i}')
            picked_groups.add(q['group']);picked_shapes.add(alpha_key(q['source']))
            trial=hashlib.sha256(f"{row['example_id']}:{k}".encode()).hexdigest()
            exposures.append(dict(trial_id=trial,example_id=row['example_id'],query_key=k,query_id=q['id'],
                anchor_id=ids[0],fold=i+1,group=q['group'],score_ratio=ratio,bm25=score,
                prompt_tokens=len(tokens),prompt_sha256=net.prompt_digest(tokens)))
            loads[k]+=1;used_queries.add(k)
    assert len(exposures)==4*len(entries) and len({e['trial_id'] for e in exposures})==len(exposures)
    qs=[panel[k] for k in sorted(used_queries)]
    write_rows(T/'queries.jsonl',qs);write_rows(T/'exposures.jsonl',exposures)
    widths={k:128*((max(e['prompt_tokens'] for e in exposures if e['query_key']==k)+127)//128) for k in used_queries}
    assert max(widths.values())+96<=2048
    fixed(T/'training-widths.json',widths)
    contract=dict(complete=True,seed=SEED,examples=len(entries),eligible_train_queries=len(seen),panel_queries=len(panel),
        selected_queries=len(used_queries),groups=len({q['group'] for q in qs}),trials=len(exposures),trials_per_example=4,
        score='Sum of distinct credited normalized child rewrites from usable model pivots across four other training predicates; 0 for each query without a credited pivot descendant.',
        dataset_sha256=digest(DATA),bank_sha256=digest(BANK),embargo_sha256=digest(EMBARGO),queries_sha256=digest(T/'queries.jsonl'),
        exposures_sha256=digest(T/'exposures.jsonl'),widths_sha256=digest(T/'training-widths.json'),
        assignment_code_sha256=digest(Path(__file__)),lexical_policy_sha256=digest(Path(retrieval.__file__)),
        parent_sha256=digest(args.adapter/'adapter_model.safetensors'),model_seed=12839,mutation_seed=7493,
        queries_per_group_in_panel=3,query_match_pool=8,score_ratio_below_0_7=sum(e['score_ratio']<.7 for e in exposures),
        max_prompt=max(e['prompt_tokens'] for e in exposures),min_prompt=min(e['prompt_tokens'] for e in exposures),
        max_exposures_per_query=max(loads.values()),min_exposures_per_query=min(loads.values()))
    fixed(T/'assignment-protocol.json',contract);print(json.dumps(contract),flush=True)
if __name__=='__main__':main()
