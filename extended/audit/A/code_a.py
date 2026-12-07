"""Fixed-size, paired, stratified moving-block bootstrap.
No model inference or policy refitting. CPU implementation; accepts an independent workspace.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse, concurrent.futures as cf, hashlib, io, json, pathlib, re, zipfile, urllib.request, time
import numpy as np
import pandas as pd
P=pathlib.Path
COMMIT='5f56ccf593d592f561f5b5f0e04a960dcb2b4fb4'
BASE=(P(__file__).resolve().parents[3]).as_uri()+'/'
FILES={'primary':'evidence/phaseA_per_query_metrics.csv','external':'analysis/calibration_and_utility/inputs/external_primary_per_query_runner_audit_deduplicated.csv'}
EXPECTED={'svox':1000,'svox_night':823,'svox_rain':937,'amstertime':1000,'sped':607,'san_francisco_partial_embedded_gps':233,'nordland':27592,'st_lucia':1464,'baidu':3208}
PRIMARY=list(EXPECTED)[:6]; EXTERNAL=list(EXPECTED)[6:]; RET=['boq-dinov2','salad']; LABELS=['policy_minus_uniform20','policy_minus_margin','policy_minus_uniform50']
TARGET={'primary':np.array([.641304347826087,.2608695652173913,.13043478260869565]),'external':np.array([-.3052938259360278,1.515621125713, -.743863128867])}
SCENARIOS={'iid_reference':(1,1),'small':(25,5),'medium':(100,20),'large':(250,50)}
B=20000; CHUNK=200; SEED=20261205

def digest(b): return hashlib.sha256(b).hexdigest()
def atomic(path, data):
    path=P(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_bytes(data); os.replace(tmp,path)
    if path.read_bytes()!=data: raise IOError(f'Write verification failed: {path}')
def dump(path,obj): atomic(path,(json.dumps(obj,sort_keys=True,indent=2)+'\n').encode())
def get_input(root,key):
    f=root/'inputs'/P(FILES[key]).name
    if not f.exists():
        print('Downloading pinned release',key,flush=True)
        with urllib.request.urlopen(BASE+FILES[key],timeout=180) as r: b=r.read()
        atomic(f,b)
    return f

def binary(x,name):
    a=np.asarray(x,dtype=float)
    if not np.isin(a,[0,1]).all(): raise ValueError('Nonbinary '+name)
    return a.astype(np.int16)

def prepare(primary,external,manifest):
    p=pd.read_csv(primary); e=pd.read_csv(external)
    methods=['retrieval_m0','uniform_m20','uniform_m50','entropy_batch','margin_same_cost']
    p=p[p.method.isin(methods)].copy(); p['r1']=binary(p.r1,'primary r1')
    if p.duplicated(['dataset','retriever','query_position','query_index','method']).any(): raise ValueError('Duplicate primary observation')
    ix=['dataset','retriever','query_position','query_index']
    a=p.pivot(index=ix,columns='method',values='r1'); b=p.pivot(index=ix,columns='method',values='budget')
    if a.isna().any().any() or b.isna().any().any(): raise ValueError('Incomplete primary rows')
    for c,depth in [('retrieval_m0',0),('uniform_m20',20),('uniform_m50',50)]:
        assert (b[c]==depth).all(), c
    for c in ['entropy_batch','margin_same_cost']:
        assert b[c].isin([0,50]).all(),c
        assert np.array_equal(a[c],np.where(b[c]==0,a.retrieval_m0,a.uniform_m50)),c
    a=a.reset_index().rename(columns={'entropy_batch':'frozen_policy_correct','margin_same_cost':'margin_policy_correct','uniform_m20':'uniform_m20_correct','uniform_m50':'uniform_m50_correct'})
    a=a[ix+['frozen_policy_correct','margin_policy_correct','uniform_m20_correct','uniform_m50_correct']]
    if e.duplicated(ix).any(): raise ValueError('Duplicate external record')
    for c in ['retrieval_correct','uniform_m20_correct','uniform_m50_correct','frozen_policy_correct','margin_policy_correct']: e[c]=binary(e[c],c)
    for c,budget in [('frozen_policy_correct','frozen_policy_budget'),('margin_policy_correct','margin_policy_budget')]:
        assert e[budget].isin([0,50]).all(),budget
        assert np.array_equal(e[c],np.where(e[budget]==0,e.retrieval_correct,e.uniform_m50_correct)),c
    e=e[a.columns]; allr=pd.concat([a,e],ignore_index=True)
    assert len(allr)==73728 and set(allr.dataset)==set(EXPECTED) and set(allr.retriever)==set(RET)
    paths=sorted(P(l.strip()).name for l in P(manifest).read_text().splitlines() if '/queries/' in l)
    assert len(paths)==1464 and len(set(paths))==1464
    captures=[]; traversals=set()
    for name in paths:
        m=re.search(r'@(\d{6}_\d{4})_(\d+)@',name)
        if not m: raise ValueError('Missing St Lucia capture ID: '+name)
        traversals.add(m[1]); captures.append(int(m[2]))
    assert len(traversals)==1 and len(set(captures))==1464
    vec={}; order_audit=[]
    for ds,n in EXPECTED.items():
        g=allr[allr.dataset==ds]; pairs=[]; qid=None
        for retr in RET:
            z=g[g.retriever==retr].sort_values('query_position')
            assert len(z)==n and np.array_equal(z.query_position,np.arange(n)) and z.query_index.nunique()==n,(ds,retr)
            ids=z.query_index.to_numpy(dtype=int)
            if qid is None: qid=ids
            else: assert np.array_equal(qid,ids),(ds,'retriever pair mismatch')
            f=binary(z.frozen_policy_correct,'policy')
            pairs.append(np.stack([f-binary(z[c],c) for c in ['uniform_m20_correct','margin_policy_correct','uniform_m50_correct']],axis=1))
        # Keep both retrievers in the same resampled physical-query vector.
        pair=pairs[0]+pairs[1]
        if ds=='nordland':
            assert np.array_equal(np.sort(qid),np.arange(n)); order=np.argsort(qid); frames=qid[order]
        elif ds=='st_lucia':
            assert np.array_equal(np.sort(qid),np.arange(n)); capture=np.array(captures)[qid]; order=np.argsort(capture); frames=capture[order]
        else: order=np.arange(n); frames=qid
        vec[ds]=pair[order].astype(np.int64)
        order_audit.extend(dict(dataset=ds,ordered_position=i,query_index=int(qid[j]),capture_frame=int(frames[i]) if ds in ('nordland','st_lucia') else None) for i,j in enumerate(order))
    for group,ds in [('primary',PRIMARY),('external',EXTERNAL)]:
        actual=sum(vec[x].sum(axis=0) for x in ds)*50/sum(EXPECTED[x] for x in ds)
        print(group,'point estimates (pp):',actual,flush=True)
        if not np.allclose(actual,TARGET[group],atol=1e-6,rtol=0): raise RuntimeError(f'Frozen R2.4 point estimates mismatch: {group}: {actual}')
    return vec,pd.DataFrame(order_audit)

def sample_sums(v,L,rng,size):
    n=len(v)
    if L==1:
        u,c=np.unique(v,axis=0,return_counts=True)
        return rng.multinomial(n,c/n,size=size)@u
    if not 1<L<=n: raise ValueError('Invalid block length')
    # Noncircular moving blocks; every start in 0..n-L equally likely.
    # Draw ceil(n/L) blocks and trim the last block to the original stratum size.
    pre=np.vstack([np.zeros((1,v.shape[1]),dtype=np.int64),v.cumsum(axis=0)])
    q,r=divmod(n,L); starts=rng.integers(0,n-L+1,size=(size,q))
    out=(pre[starts+L]-pre[starts]).sum(axis=1)
    if r:
        s=rng.integers(0,n-L+1,size=size); out+=pre[s+r]-pre[s]
    return out

def one_chunk(task,vec,out,spec):
    scenario,k=task; start=k*CHUNK; end=min(B,start+CHUNK); path=out/'chunks'/scenario/f'{k:04d}.npz'
    if path.exists():
        try:
            with np.load(path,allow_pickle=False) as z:
                a=z['sums']; assert str(z['spec'])==spec and int(z['start'])==start and int(z['end'])==end and a.shape==(end-start,9,3) and str(z['sha'])==digest(a.tobytes())
                return task,True
        except Exception as ex: raise RuntimeError(f'Invalid existing checkpoint {path}; preserve and investigate') from ex
    rng=np.random.default_rng(np.random.SeedSequence([SEED,list(SCENARIOS).index(scenario),k])); nL,sL=SCENARIOS[scenario]
    a=np.stack([sample_sums(v,nL if ds=='nordland' else sL if ds=='st_lucia' else 1,rng,end-start) for ds,v in vec.items()],axis=1)
    buf=io.BytesIO(); np.savez_compressed(buf,sums=a,spec=spec,start=start,end=end,sha=digest(a.tobytes())); atomic(path,buf.getvalue()); return task,False

def run(workspace,workers):
    out=P(workspace)/'entropybudget_R2_round2'/'code_A_block_bootstrap_v1'; out.mkdir(parents=True,exist_ok=True)
    pp,ep=[get_input(out,k) for k in ('primary','external')]
    manifest=P(workspace)/'data_external_q1_v3/st_lucia/all_images_paths.txt'
    vec,order=prepare(pp,ep,manifest)
    order_bytes=order.to_csv(index=False).encode(); atomic(out/'query_order_audit.csv',order_bytes)
    meta=dict(commit=COMMIT,inputs={str(p.name):digest(p.read_bytes()) for p in [pp,ep,manifest]},order_sha=digest(order_bytes),numpy=np.__version__,B=B,chunk=CHUNK,seed=SEED,scenarios=SCENARIOS,counts=EXPECTED,source_sha=digest(P(__file__).read_bytes()),design='paired physical query; fixed stratum sizes; noncircular moving blocks for Nordland and St Lucia; iid primary and Baidu')
    spec=digest(json.dumps(meta,sort_keys=True).encode()); sm=out/'run_spec.json'
    if sm.exists() and json.loads(sm.read_text())!=json.loads(json.dumps(meta)): raise RuntimeError('Configuration/input changed; use a new run directory; no mixing')
    dump(sm,meta)
    tasks=[(s,k) for s in SCENARIOS for k in range((B+CHUNK-1)//CHUNK)]
    done=0; reused=0
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for task,old in pool.map(lambda t:one_chunk(t,vec,out,spec),tasks):
            done+=1; reused+=old
            if done%10==0 or done==len(tasks): print(f'Checkpoint batches {done}/{len(tasks)} | reused {reused}',flush=True)
    rows=[]
    for scenario in SCENARIOS:
        chunks=[]
        for k in range((B+CHUNK-1)//CHUNK):
            with np.load(out/'chunks'/scenario/f'{k:04d}.npz',allow_pickle=False) as z: chunks.append(z['sums'])
        draws=np.concatenate(chunks); assert len(draws)==B
        for group,ds in [(d,[d]) for d in EXPECTED]+[('primary',PRIMARY),('external',EXTERNAL)]:
            n=sum(EXPECTED[x] for x in ds); ix=[list(EXPECTED).index(x) for x in ds]
            v=draws[:,ix,:].sum(axis=1)*50/n; est=sum(vec[x].sum(axis=0) for x in ds)*50/n
            low,high=np.quantile(v,[.025,.975],axis=0)
            for j,label in enumerate(LABELS): rows.append(dict(scenario=scenario,group=group,contrast=label,n_physical_queries=n,n_retriever_records=2*n,point_pp=est[j],ci_low_pp=low[j],ci_high_pp=high[j],bootstrap_mean_pp=v[:,j].mean(),replicates=B,nordland_block=SCENARIOS[scenario][0],st_lucia_block=SCENARIOS[scenario][1]))
    df=pd.DataFrame(rows); atomic(out/'all_contrasts.csv',df.to_csv(index=False).encode()); main=df[df.group.isin(['primary','external'])]; atomic(out/'manuscript_contrasts.csv',main.to_csv(index=False).encode())
    dump(out/'RESULTS_STATUS.json',dict(status='PASS',point_estimates_validated=True,physical_queries=36864,retriever_records=73728,bootstrap_replicates_per_scenario=B,checkpoint_batches=len(tasks),reused_batches=reused,primary='iid stratified; no established temporal ordering',external='Nordland/St Lucia blocks, Baidu iid; fixed dataset weights',run_spec_sha=spec))
    target=out.parent/'Code_A_R2_results.zip'; tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and 'inputs' not in f.relative_to(out).parts and 'chunks' not in f.relative_to(out).parts: z.write(f,f.relative_to(out))
        z.write(P(__file__),'code_a.py')
    with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
    os.replace(tmp,target); print(main.to_string(index=False)); print('PASS | Return:',target,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',required=True);ap.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1));a=ap.parse_args();run(a.workspace,max(1,a.workers))
