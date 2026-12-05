"""Evaluate frozen example/target exposures with a shared parent and per-trial search histories."""
from collections import Counter,defaultdict
from functools import lru_cache
import fcntl
from functools import partial
import os
import random
from training_bindings import *
from rl.equality_explorer.mutation_membership import normalize_menu, proven_outside
from rl.equality_explorer import exclusion_decode
BATCH=32

def draw_fixed(width):
    return partial(exclusion_decode.draw_batch, padded_width=width)

def record_find(hist,ack,body,root,tok):
    encoded=tok.encode(ack['candidate'],add_special_tokens=False)
    hist.apply(ack,body,encoded)
    if ack['discovery']:
        for txt,n in root['menu'].items():
            if n==ack['normalized_candidate']: hist.blocked.add(tok.encode(txt,add_special_tokens=False))

def finish_trial(s,normalize,verify,larger,menus):
    q=s['query'];key=q['input_key'];root=s['root'];oracle=s['oracle']
    ref=root['reference'];found=oracle.histories[key].found;support=None if root['unresolved_menu'] else set(root['menu'].values())
    pivots=[(m['ack']['normalized_candidate'],m['raw']['candidate'],m['raw']['global_ordinal'])
            for m in s['middle'] if m['ack']['discovery'] and proven_outside(m['ack']['normalized_candidate'],support)]
    cursor=0;local=[];used=set();children=[]
    for slot in range(17,33):
        choice=None;stage='local_root';parent=(ref['source'],q['source'],0)
        for offset in range(len(pivots)):
            ix=(cursor+offset)%len(pivots);candidate_parent=pivots[ix]
            menu=menus(key,candidate_parent[1])
            avail=[t for t,n in menu.items() if n not in found]
            if avail:
                choice=(menu,avail);stage='local_pivot';parent=candidate_parent;cursor=(ix+1)%len(pivots);used.add(parent[0])
                break
        if choice is None:
            menu=root['menu'];choice=(menu,[t for t,n in menu.items() if n not in found])
        menu,avail=choice
        if not avail:
            local.append(dict(unused=True,allocated_slot=slot,stage=stage,reason='empty_remaining_menus'));continue
        seed=stable_seed(7493,'hybrid-stage3-v1',key,slot,parent[0]);text=random.Random(seed).choice(avail)
        prev=len(found)
        ack=oracle.score(dict(id=q['id'],input_key=key,seed=seed,ordinal=oracle.histories[key].next_ordinal,candidate=text))
        assert ack['normalized_candidate']==menu[text] and not (ack['exclude_body'] and not ack['discovery'])
        ack.update(allocated_slot=slot,stage=stage,parent_key=parent[0],parent_candidate=parent[1],parent_slot=parent[2],
                   eligible_before_draw=len(avail),prior_find_count=prev,outside_root_menu=bool(ack['typed'] and proven_outside(ack['normalized_candidate'],support)))
        if stage=='local_pivot' and ack['discovery']: children.append(ack['normalized_candidate'])
        local.append(ack)
    assert len(set(children))==len(children)
    return dict(**s['exposure'],example_ids=[s['exposure']['anchor_id'],s['exposure']['example_id']],middle=s['middle'],local=local,
                verified_children=children,distinct_verified=len(children),usable_pivots=len(used),eligible_pivots=len(pivots),
                width=s['width'],batch_index=s['batch_index'],batch_position=s['batch_position'])

def summarize(exposures,entries,protocol):
    out=[];alltrials=defaultdict(list);bank={e['example_id']:e for e in entries}
    counts=Counter()
    for exp in exposures:
        result=read(T/'trials'/(exp['trial_id']+'.json'))
        assert all(result[k]==exp[k] for k in exp)
        children=[v['normalized_candidate'] for v in result['local'] if v['stage']=='local_pivot' and not v.get('unused') and v['discovery']]
        actual_parents={v['parent_key'] for v in result['local'] if v['stage']=='local_pivot' and not v.get('unused')}
        assert children==result['verified_children'] and len(set(children))==len(children) and len(actual_parents)==result['usable_pivots']
        assert len(result['middle'])==8 and len(result['local'])==16
        alltrials[exp['example_id']].append(dict(trial_id=exp['trial_id'],input_key=exp['query_key'],distinct_verified=len(children),
            verified_children=children,usable_pivots=len(actual_parents),eligible_pivots=result['eligible_pivots']))
        counts.update(trials=1,model_draws=8,local_draws=sum(not v.get('unused') for v in result['local']),
            trials_with_usable_pivot=int(bool(actual_parents)),positive_trials=int(bool(children)),child_credits=len(children))
    assert set(alltrials)==set(bank) and counts['trials']==4*len(bank)
    for ex in sorted(bank):
        e=bank[ex];trials=alltrials[ex]
        assert len({t['input_key'] for t in trials})==4
        out.append(dict(example_id=ex,input_key=e['input_key'],pivot_normalized_key=e['normalized_candidate'],
             distinct_verified=sum(v['distinct_verified'] for v in trials),trials=trials))
    write_rows(T/'transfer-yields.jsonl',out)
    fixed(T/'transfer-yields.report.json',dict(complete=True,bank_sha256=digest(BANK),sha256=digest(T/'transfer-yields.jsonl'),
          examples=len(out),trials_per_example=4,adapter_sha256=protocol['adapter_sha256'],counts=dict(counts),
          histogram=dict(sorted(Counter(d['distinct_verified'] for d in out).items())),exposures_sha256=digest(T/'exposures.jsonl'),
          protocol_sha256=digest(T/'measurement-protocol.json')))
    print('Complete',dict(counts),flush=True)

def main():
    t=T/'trials'; t.mkdir(exist_ok=True)
    lock=(T/'training-writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    queries={r['input_key']:r for r in read_rows(T/'queries.jsonl')}
    exposures=list(read_rows(T/'exposures.jsonl'));entries=list(read_rows(BANK));defs={e['example_id']:e for e in entries}
    sizes=read(T/'training-widths.json'); assignment=read(T/'assignment-protocol.json')
    assert assignment['exposures_sha256']==digest(T/'exposures.jsonl') and assignment['queries_sha256']==digest(T/'queries.jsonl')
    assert assignment['parent_sha256']==digest(args.adapter/'adapter_model.safetensors')
    protocol=dict(batch_size=BATCH,horizon=96,temperature=.8,context_limit=2048,
        assignment_sha256=digest(T/'assignment-protocol.json'),roots_receipt_sha256=digest(T/'roots-receipt.json'),
        adapter_sha256=assignment['parent_sha256'],base_receipt_sha256=digest(args.base_receipt),
        mutation_seed=7493,model_seed=12839,widths_sha256=digest(T/'training-widths.json'),scorer_sha256=digest(Path(__file__)),
        bindings_sha256=digest(E/'training_bindings.py'),neural_module_sha256=digest(Path(net.__file__)),
        sampler_module_sha256=digest(Path(exclusion_decode.__file__)),train_query_statistic='sum of distinct credited local_pivot children across all four exposures')
    fixed(T/'measurement-protocol.json',protocol)
    roots={k:read(T/'roots'/(k+'.json')) for k in queries}
    grouped=defaultdict(list)
    for x in exposures: grouped[sizes[x['query_key']]].append(x)
    batches=[(width, chunk[i:i+BATCH]) for width in sorted(grouped,reverse=True) for chunk in
             [sorted(grouped[width],key=lambda e:(e['query_key'],e['example_id']))] for i in range(0,len(chunk),BATCH)]
    print(f'{len(exposures)} transfer trials in {len(batches)} registered batches',flush=True)
    model,tok,_,_,_=net.load(args)
    eos=model.generation_config.eos_token_id;stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id};stops.discard(None)
    with net.native(args,T/'measure-classes') as (norm,verify,large):
        normalize=lru_cache(maxsize=65536)(norm.normalize)
        @lru_cache(maxsize=32768)
        def check_large(k,text):return large(queries[k],text)
        def larger(q,text):return check_large(q['input_key'],text)
        @lru_cache(maxsize=16384)
        def menus(k,pivot):
            q=queries[k]
            out, _ = normalize_menu(mutation_menu(q['context'],pivot), q['context'], normalize,
                                    lambda candidate: verify(q, candidate))
            return out
        for b,(width,items) in enumerate(batches):
            if all((t/(e['trial_id']+'.json')).exists() for e in items):continue
            states=[];draw=draw_fixed(width)
            for pos,e in enumerate(items):
                k=e['query_key'];q=queries[k];root=roots[k]
                ret=dict(id=q['id'],input_key=k,examples=[defs[e['anchor_id']],defs[e['example_id']]])
                prompt,ids=net.make_prompt(tok,q,ret,2048,96)
                assert net.prompt_digest(prompt)==e['prompt_sha256'] and len(prompt)==e['prompt_tokens'] and ids==[e['anchor_id'],e['example_id']]
                oracle=ExclusionOracle([q],{k:root['reference']},verify,normalize,larger,budget=32)
                history=net.VerifiedFinds(96)
                for ack in root['initial']:
                    oracle.histories[k].observe(ack)
                    record_find(history,ack,tok.encode(ack['candidate'],add_special_tokens=False),root,tok)
                states.append(dict(exposure=e,query=q,root=root,oracle=oracle,history=history,prompt=prompt,middle=[],
                    width=width,batch_index=b,batch_position=pos))
            padded=states+[states[-1]]*(BATCH-len(states))
            for ordinal in range(1,9):
                seeds=[stable_seed(12839,'hybrid-rag-middle',s['query']['id'],ordinal) for s in padded]
                sampled=draw(model,tok,[s['prompt'] for s in padded],[s['history'].blocked for s in padded],seeds,96,.8,stops)
                for s,seed,(tokens,stopped,candidate) in zip(states,seeds[:len(items)],sampled[:len(items)],strict=True):
                    q=s['query'];history=s['history'];body=tokens[:-1] if stopped else tokens
                    assert not history.blocked.contains(body)
                    raw=dict(id=q['id'],input_key=q['input_key'],ordinal=ordinal,global_ordinal=ordinal+8,seed=seed,candidate=candidate,
                        token_ids=tokens,stopped=stopped,prior_find_count=len(history.keys))
                    ack=s['oracle'].score({**raw,'ordinal':ordinal+8})
                    record_find(history,ack,body,s['root'],tok)
                    s['middle'].append(dict(raw=raw,ack=ack))
            for s in states:
                result=finish_trial(s,normalize,verify,larger,menus)
                dst=t/(s['exposure']['trial_id']+'.json')
                if dst.exists():
                    # A restarted native subprocess assigns fresh request ordinals.
                    # Reconcile all other fields and preserve the original trial bytes.
                    def semantic(value):
                        if isinstance(value, list): return [semantic(child) for child in value]
                        if isinstance(value, dict):
                            return {key:semantic(child) for key,child in value.items()
                                    if not (key=='id' and isinstance(child,int) and 'status' in value and 'input_key' not in value)}
                        return value
                    if semantic(read(dst))!=semantic(result):
                        put(T/'partial-batch-mismatch.json',result)
                        raise ValueError(f'Restarted batch disagrees with prior committed trial {dst.name}')
                    fixed(T/('resumed-'+dst.name),dict(trial_id=s['exposure']['trial_id'],prior_sha256=digest(dst),
                          all_fields_matched_except_native_request_ids=True))
                else:
                    put(dst,result)
            print(f'Completed batch {b+1}/{len(batches)}; trials {sum(1 for _ in t.glob("*.json"))}/{len(exposures)}',flush=True)
    summarize(exposures,entries,protocol)

if __name__=='__main__':main()
