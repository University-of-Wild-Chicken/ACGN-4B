"""Prepare the native references and first eight mutations once per transfer query."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
import time
from training_bindings import *
from rl.equality_explorer.mutation_membership import normalize_menu

_WORKER=None
def native_root(q,root_teachers):
    global _WORKER
    if _WORKER is None:
        _WORKER=net.native(args,T/f'prepare-classes-{os.getpid()}')
        norm,verify,larger=_WORKER.__enter__()
        _WORKER=(_WORKER,norm,verify,larger)
    _,norm,verify,larger=_WORKER
    k=q['input_key']; fp=T/'roots'/(k+'.json')
    if fp.exists(): return k
    source=norm.normalize(q['context'],q['source'])
    targets=[norm.normalize(q['context'],t) for t in sorted(root_teachers)]
    if not targets or any(n.get('unresolved_obligations') for n in [source,*targets]):
        raise ValueError(f'Unresolved source or teacher {q["id"]} {k}')
    reference=dict(source=source['normalized_sha256'],source_ast=source['ast_sha256'],teachers=sorted({t['normalized_sha256'] for t in targets}))
    menu, unresolved = normalize_menu(mutation_menu(q['context'],q['source']), q['context'], norm.normalize,
                                      lambda candidate: verify(q, candidate))
    seed=stable_seed(7493,'exclusion-mutation',k)
    pool=SearchPool(list(menu),menu,seed)
    oracle=ExclusionOracle([q],{k:reference},verify,norm.normalize,larger,budget=32)
    initial=[]
    for slot in range(1,9):
        if not pool.available: raise ValueError(f'Training query {k} exhausted before slot {slot}')
        proposal=pool.propose()
        ack=oracle.score(dict(id=q['id'],input_key=k,ordinal=slot,seed=seed,candidate=proposal))
        pool.acknowledge(proposal,ack); initial.append(ack)
    put(fp,dict(id=q['id'],input_key=k,reference=reference,menu=menu,unresolved_menu=unresolved,initial=initial));return k

def main():
    queries={q['input_key']:q for q in read_rows(T/'queries.jsonl')}
    teachers=defaultdict(set)
    for r in read_rows(DATA):
        if r['split']=='train':
            k=contextual_key(r)
            if k in queries: teachers[k].add(net.aligned_teacher(r,queries[k]))
    (T/'roots').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,k in enumerate(pool.map(native_root,queries.values(),[teachers[k] for k in queries]),1):
            if i%20==0: print(f'{i}/{len(queries)} root histories',flush=True)
    fixed(T/'roots-receipt.json',dict(complete=True,roots=len(queries),assignment_sha256=digest(T/'assignment-protocol.json'),
           sha256={k:digest(T/'roots'/(k+'.json')) for k in queries},code_sha256=digest(Path(__file__))))
if __name__=='__main__':main()
