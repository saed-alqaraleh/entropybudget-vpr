"""Direct request stopwatch for Baidu. Offline fixed-cohort calibration.
Reuse the exact historical benchmark's model/data/scoring helpers, without its
separate retrieval and local-path timing passes. No training. GPU only.
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, hashlib, json, os, random, sys, time, zipfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
COMMIT='5f56ccf593d592f561f5b5f0e04a960dcb2b4fb4'
URL=(Path(__file__).resolve().parents[3]/'profiling/a100/baidu/e2e_raw_query_timings.csv').as_uri()
GPU='NVIDIA A100-SXM4-40GB'; SEED=20260818; ORDER_SEED=20261205
POLICIES=('uniform_m20','entropy_budget','uniform_m50')
SOURCE_HASHES={'src/benchmark_e2e_resilient.py':{'fbe220897a00090d48972925f97b6ddde0b7db171bc5af356d01ef256eed2ab8','8ce446af9b9bd95d492d17892b6aa49425e51453ef15490534a981bb6abd9496'},'src/Q1_Budget_Safe_Allocator_v1.py':{'a19fe59b03ab006272d10e90dfb3ef7952e9e33a62e330e7bea0d9f4c3f513fa'},'src/Q1_External_Confirmatory_Runner_v3.py':{'372d05b984e5a58e428db7150b86665cb4c75aae40c234871d167a50cbb18a01'},'src/vprbudget/data.py':{'b177248dc2c05d2727fb152f3ea6055b23332323750b27e844b76b695a9826da'}}
WEIGHTS={'dinov2_12288.pth':'d72ee0ce899e2790be6cf6d1d57f75dfad0c76475bd2198e6dc0c3f0221b3583','dinov2_vitb14_pretrain.pth':'0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73','superpoint_lightglue_v0-1_arxiv.pth':'6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a','superpoint_v1.pth':'52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e'}
def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def atomic(path,b):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(b);os.replace(tmp,path)
    if path.read_bytes()!=b:raise IOError('Drive readback failed '+str(path))
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def save_record(p,row):atomic(p,canonical({'payload':row,'sha256':sha(canonical(row))}))
def read_record(p):
    x=json.loads(p.read_text());assert x['sha256']==sha(canonical(x['payload'])),str(p);return x['payload']
def same_or_write(p,x):
    if p.exists():
        if read_record(p)!=x:raise RuntimeError(f'Frozen record differs: {p}. Never mix runs.')
    else:save_record(p,x)
def historical(workspace,pkg,out):
    f=out/'original_a100_baidu.csv'
    if not f.exists():
        existing=pkg/'profiling/a100/baidu/e2e_raw_query_timings.csv'
        if existing.is_file():data=existing.read_bytes()
        else:
            archive=workspace/'EntropyBudget_Resilient_GPU_V2_Return_VERIFIED_20261106.zip'
            data=None
            if archive.is_file():
                with zipfile.ZipFile(archive) as z:
                    names=[n for n in z.namelist() if n.endswith('baidu/e2e_raw_query_timings.csv')]
                    if len(names)==1:data=z.read(names[0])
            if data is None:
                with urllib.request.urlopen(URL,timeout=120) as r:data=r.read()
        atomic(f,data)
    x=pd.read_csv(f);assert len(x)==600 and set(x.method)==set(POLICIES)
    groups={p:x[x.method==p].sort_values('query_slot').reset_index(drop=True) for p in POLICIES}
    for p,g in groups.items():
        assert len(g)==200 and np.array_equal(g.query_slot,np.arange(200)) and g.query_index.nunique()==200
        assert np.array_equal(g.query_index,groups['entropy_budget'].query_index)
        assert np.array_equal(g.query_position,groups['entropy_budget'].query_position)
    a=groups['entropy_budget'];assert set(a.budget)=={0,50} and int(a.budget.sum())==4000
    assert (groups['uniform_m20'].budget==20).all() and (groups['uniform_m50'].budget==50).all()
    return a,f

def preload_weights(cache,local):
    cache.mkdir(parents=True,exist_ok=True);local.mkdir(parents=True,exist_ok=True)
    for name,h in WEIGHTS.items():
        a,b=cache/name,local/name
        if a.is_file() and file_sha(a)==h and not b.is_file():
            import shutil; shutil.copyfile(a,b)
        if b.exists() and file_sha(b)!=h:raise RuntimeError('Unexpected local model weight '+str(b))
def persist_weights(cache,local):
    import shutil
    for name,h in WEIGHTS.items():
        p=local/name;dest=cache/name
        if not p.is_file() or file_sha(p)!=h:raise RuntimeError('Original checkpoint fingerprint not reproduced: '+name)
        if dest.exists():
            if file_sha(dest)!=h:raise RuntimeError('Persistent model cache corrupted: '+name)
        else:
            temp=dest.with_suffix('.tmp');shutil.copyfile(p,temp);assert file_sha(temp)==h;os.replace(temp,dest)

def parallel_mirror(bench,ds,candidates,cfg,master,local):
    ids=np.unique(candidates[:,:50]);pairs=[]
    for i in ids:
        p=ds.database_paths[int(i)];a=bench._feature_cache_path(master,p,cfg);b=bench._feature_cache_path(local,p,cfg);pairs.append((a,b))
    # Only offline I/O runs concurrently. No concurrent GPU measurement or matching.
    def copy(ab):return bench._copy_local_retry(*ab)
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for j,_ in enumerate(pool.map(copy,pairs),1):
            if j%500==0:print(f'Gallery cache staged {j}/{len(pairs)}',flush=True)
    bench._assert_cache_coverage(ds,local,cfg,candidates,'R2 LOCAL GALLERY MIRROR')

def request(bench,ctx,ds,index,transform,ret,slot,qp,policy,threshold,tie_slot,expected_budget,cache):
    from vprbudget.scoring import global_score,global_reliability
    torch=ctx['torch'];cfg=ctx['cfg'];device=ctx['device'];hist=ctx['hist'];qid=int(ret['query_indices'][qp]);im=ds.query_paths[qid]
    # Direct wall-clock interval. No Drive writes or unrelated requests inside.
    bench._sync(torch);t0=time.perf_counter_ns()
    desc=bench._model_descriptor(ctx['bo_q'],im,transform,device,torch)
    D,I=index.search(np.ascontiguousarray(desc[None,:],dtype=np.float32),100)
    d=np.sqrt(np.maximum(D[0],0)).astype(np.float64); cand=I[0].astype(np.int64)
    if policy=='entropy_budget':
        h=float(hist.retrieval_entropy(d[None,:],.10)[0]);b=50 if (h>threshold or (h==threshold and slot>=tie_slot)) else 0
    else:b=20 if policy=='uniform_m20' else 50
    G=global_score(d,cfg.beta_global);cg=global_reliability(d,cfg.softmax_temperature,cfg.global_reliability_weights)
    best,stages=bench._query_local_pipeline(im,cand,ds,b,ctx,G,cg,cache,'prebuilt')
    final_id=int(cand[best]);bench._sync(torch);ms=(time.perf_counter_ns()-t0)/1e6
    if b!=expected_budget:raise RuntimeError(f'Frozen gate changed at slot {slot}: {b} != {expected_budget}. Do not substitute new policy.')
    return dict(query_slot=int(slot),query_position=int(qp),query_index=qid,method=policy,budget=b,verified_pairs=b,direct_request_ms=float(ms),top1_candidate_position=int(best),top1_candidate_identity=final_id,live_top100_identity_sha256=sha(cand.tobytes()),**stages)

def run(workspace,pkg,scratch):
    import torch, cv2, faiss
    workspace=Path(workspace).resolve();pkg=Path(pkg).resolve();scratch=Path(scratch);scratch.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0)!=GPU:raise RuntimeError(f'Original GPU required: {GPU}. Current: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}. Stop; no alternative-GPU results will be written.')
    out=workspace/'entropybudget_R2_round2'/'code_B_direct_baidu_A100_v1';out.mkdir(parents=True,exist_ok=True)
    for p,hs in SOURCE_HASHES.items():
        if not (pkg/p).is_file() or file_sha(pkg/p) not in hs:raise RuntimeError('Unverified historical source '+p)
    sys.path.insert(0,str(pkg/'src'));import benchmark_e2e_resilient as bench
    from vprbudget.data import load_dataset
    orig,orig_path=historical(workspace,pkg,out)
    positions=bench._frozen_subsets(workspace,['baidu'],200,SEED)['baidu'];assert np.array_equal(positions,orig.query_position.to_numpy()),'Cohort differs from original A100'
    man=workspace/'entropybudget_e2e_persistent_runs'/'dataset_manifests';ds=load_dataset('baidu',workspace/'data_external_q1_v3',manifest_dir=man)
    ret_path=workspace/'q1_external_confirmatory_v3/boq-dinov2/retrieval/baidu.npz'
    with np.load(ret_path,allow_pickle=False) as z:ret={k:z[k].copy() for k in z.files}
    assert np.array_equal(ret['query_indices'][positions],orig.query_index.to_numpy())
    assert ret['candidates'].shape==(3208,100) and ds.n_database==5207
    stage=bench._stage_local_queries(ds,ret,positions,scratch)
    local_weights=Path.home()/'.cache/torch/hub/checkpoints';weight_cache=workspace/'entropybudget_R2_round2'/'persistent_model_weights'
    preload_weights(weight_cache,local_weights)
    ctx=bench._load_models_and_sources(pkg,workspace);cfg=ctx['cfg'];persist_weights(weight_cache,local_weights)
    provenance=ctx['boq_provenance'];assert provenance.get('repository_commit')=='1a4965ea7dfd9bd0dd846adf7a0e430f68101d12','BoQ source commit changed'
    assert provenance.get('hubconf_sha256')=='26d1cd9f1bd12b1f407b2441b7dae37223e7d0e59435ad88abebef813d7b1d2b'
    env=bench._env_info(workspace,cfg,ctx['bo_q'],provenance)
    assert env.get('lightglue_commit')=='eb42fee2d71449efb0aa5c10549752b5d75384d8','LightGlue commit changed'
    if env['torch']!='2.11.0+cu130' or env['cuda']!='13.0':print('NOTICE: framework/CUDA differs from earlier A100 run; new results must be described as a separate same-GPU session. Never pool absolute values.',flush=True)
    shards=bench._shard_dirs(workspace,'baidu');shard_hashes={p.name:file_sha(p) for p in shards}
    spec=dict(gpu=GPU,source={p:file_sha(pkg/p) for p in SOURCE_HASHES},config=file_sha(pkg/'internal_provenance/config_q1_external_superpoint_v3.json'),driver=env.get('gpu_driver'),torch=env['torch'],cuda=env['cuda'],python=env['python'],numpy=env['numpy'],faiss=env['faiss'],cv2=env['cv2'],cpu_threads=env['cpu_threads'],weights=WEIGHTS,boq_commit=provenance['repository_commit'],lightglue_commit=env['lightglue_commit'],cohort_sha=file_sha(orig_path),ret_sha=file_sha(ret_path),image_manifest_sha=stage['content_manifest_sha256'],shards=shard_hashes,runner_sha=file_sha(__file__),order_seed=ORDER_SEED,scope='direct individual image-to-selected-top1 request; offline cohort entropy threshold, gallery index and cache; no checkpoint I/O in timer; batch throughput not measured')
    same_or_write(out/'run_spec.json',spec);spec_sha=sha(canonical(spec))
    index,_=bench._make_faiss_index(shards,ds.n_database);transform=ctx['hist'].official_input_transform();cal=out/'frozen_calibration.json'
    if cal.exists():
        frozen=read_record(cal);assert frozen['spec_sha']==spec_sha
        cand=np.asarray(frozen['candidates'],dtype=np.int64)
    else:
        print('Offline live entropy calibration; NOT part of direct request stopwatch',flush=True);t=time.perf_counter();dd=[];cc=[]
        for j,qp in enumerate(positions):
            qid=int(ret['query_indices'][qp]);v=bench._model_descriptor(ctx['bo_q'],ds.query_paths[qid],transform,ctx['device'],torch)
            D,I=index.search(np.ascontiguousarray(v[None,:],dtype=np.float32),100);dd.append(np.sqrt(np.maximum(D[0],0)).astype(np.float64));cc.append(I[0].astype(np.int64))
            if (j+1)%50==0:print('Calibration',j+1,'/200',flush=True)
        cand=np.asarray(cc);e=ctx['hist'].retrieval_entropy(np.asarray(dd),.10);high=ctx['hist'].stable_top_fraction(e,.40,True);budget=np.where(high,50,0)
        # The cutoff uses the original stable-sort-reversed tie rule.
        cut=float(e[high].min());ties=np.flatnonzero((e==cut)&high);tie_slot=int(ties.min());assert np.array_equal(high,(e>cut)|((e==cut)&(np.arange(200)>=tie_slot)))
        changes=int((budget!=orig.budget.to_numpy()).sum());old_top100=sum(sha(c.astype(np.int64).tobytes())==v for c,v in zip(cand,orig.live_top100_identity_sha256))
        frozen=dict(spec_sha=spec_sha,candidates=cand.tolist(),entropy=e.tolist(),budget=budget.tolist(),threshold=cut,tie_slot=tie_slot,offline_calibration_ms=(time.perf_counter()-t)*1000,changed_original_budgets=changes,original_a100_top100_matches=old_top100)
        save_record(cal,frozen)
    assert cand.shape==(200,100) and np.array_equal(frozen['budget'],orig.budget.to_numpy()) and frozen['changed_original_budgets']==0,'Live calibration differs from original frozen allocation; preserve diagnostic and stop before timing.'
    master=workspace/'entropybudget_e2e_gallery_local_cache';local=scratch/'gallery_cache'
    prep=bench._prepare_features(ctx['extractor'],ds,ret,positions,cfg,master,ctx['device'],ctx['lg'],live_candidate_positions=cand)
    parallel_mirror(bench,ds,cand,cfg,master,local)
    print('Gallery preparation:',prep,flush=True)
    # Deterministic per-query triplets control order effects. All GPU work serial.
    rng=random.Random(ORDER_SEED);slots=list(range(200));rng.shuffle(slots);jobs=[]
    for s in slots:
        ps=list(POLICIES);rng.shuffle(ps);jobs.extend((s,p) for p in ps)
    records=out/'requests';records.mkdir(exist_ok=True);expected={}
    for s,p in jobs:expected[(s,p)]=int(orig.budget.iloc[s]) if p=='entropy_budget' else 20 if p=='uniform_m20' else 50
    def validate(r,s,p):
        assert r['spec_sha']==spec_sha and r['query_slot']==s and r['method']==p and r['query_position']==int(positions[s]) and r['query_index']==int(orig.query_index.iloc[s]) and r['budget']==expected[(s,p)] and r['verified_pairs']==r['budget']
        assert r['live_top100_identity_sha256']==sha(cand[s].astype(np.int64).tobytes()) and np.isfinite(r['direct_request_ms']) and r['direct_request_ms']>0
    def path(s,p):return records/f'{s:03d}_{p}.json'
    done=0
    for s,p in jobs:
        if path(s,p).is_file():validate(read_record(path(s,p)),s,p);done+=1
    print('Validated saved requests:',done,'/600',flush=True)
    if done<600:
        # Rewarm after every new session; do not mix warmup into measurements.
        bench._warm_query_storage(ds,ret,positions)
        print('Warmup:',bench._hardware_warmup(ctx,ds,ret,positions,index,cfg,local,'prebuilt',20),flush=True)
        for s,p in jobs:
            f=path(s,p)
            if f.exists():continue
            cv2.setRNGSeed(int(ORDER_SEED+s));torch.manual_seed(ORDER_SEED+s)
            r=request(bench,ctx,ds,index,transform,ret,s,int(positions[s]),p,float(frozen['threshold']),int(frozen['tie_slot']),expected[(s,p)],local)
            r['spec_sha']=spec_sha;validate(r,s,p);save_record(f,r);done+=1
            if done%10==0 or done==600:print(f'Validated durable requests {done}/600 | remaining {600-done}',flush=True)
    rows=[]
    for s,p in jobs:
        r=read_record(path(s,p));validate(r,s,p);rows.append(r)
    df=pd.DataFrame(rows);assert len(df)==600 and not df.duplicated(['query_slot','method']).any()
    summary=[]
    for p in POLICIES:
        g=df[df.method==p];v=g.direct_request_ms.to_numpy();assert len(g)==200
        summary.append(dict(method=p,n=200,mean_depth=float(g.budget.mean()),verified_pairs=int(g.budget.sum()),mean_ms=float(v.mean()),median_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),min_ms=float(v.min()),max_ms=float(v.max())))
    assert [x['verified_pairs'] for x in summary]==[4000,4000,10000]
    atomic(out/'direct_request_timings.csv',df.to_csv(index=False).encode());atomic(out/'direct_request_summary.csv',pd.DataFrame(summary).to_csv(index=False).encode())
    save_record(out/'RESULTS_STATUS.json',dict(status='PASS',n=600,original_cohort=True,original_allocation=True,cross_policy_live_top100_identical=True,gpu=GPU,run_spec_sha=spec_sha,scope=spec['scope'],calibration_ms=frozen['offline_calibration_ms'],original_a100_top100_matches=frozen['original_a100_top100_matches'],throughput=None,uninterrupted_batch_wall_ms=None,mean_ms_is_direct_stopwatch=True))
    result=out.parent/'Code_B_R2_Baidu_A100_results.zip';tmp=result.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and not f.name.endswith('.tmp'):z.write(f,f.relative_to(out))
        z.write(Path(__file__),'code_b.py')
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    os.replace(tmp,result);print(pd.DataFrame(summary).to_string(index=False));print('PASS | Return:',result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',required=True);p.add_argument('--package-root',required=True);p.add_argument('--scratch',default='/content/entropybudget_R2_direct_baidu');a=p.parse_args();run(a.workspace,a.package_root,a.scratch)
