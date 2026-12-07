"""Round 2 completion: batch-inclusive Baidu A100 response time.

The existing Code B data stay immutable. This separate benchmark times an
entire 200-query closed workload, all ready at a shared submission instant.
The adaptive policy computes its *live* cohort entropy allocation inside the
timer. The three policies use the same sequential query order, models,
candidate work and gallery caches. A complete stable ranking of the paid
head plus unpaid retrieval tail is emitted; top-1 must reproduce Code B.

One policy is one uninterrupted wall-clock unit. No in-interval Drive writes,
progress printing or checkpoint pauses. Resume at a policy boundary only.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json, os, random, sys, time, zipfile
import numpy as np
import pandas as pd
import entropybudget_R2_code_b as base

POLICIES = base.POLICIES
SCOPE = ("200 simultaneous image submissions, common t0 before query-dependent "
         "computation; serial execution in a shared deterministic query order; "
         "adaptive ranking prepass and allocation inside stopwatch; full ordered "
         "top100 output; gallery preparation/warmup/checkpoint I/O outside; "
         "interarrival gaps, network overhead and sustained throughput unmeasured")

def frozen_full_rank(G, n, mc, sp, cg, m, cfg, safe):
    """Same prefix-faithful fused scores as hash-verified budget_safe_top1.

    Only the return operation differs: stable sort the scored head and append
    the unchanged global tail. The first entry is the original argmax.
    """
    G = np.asarray(G, float); n = np.asarray(n, float)
    mc = np.asarray(mc, float); sp = np.asarray(sp, float); cg = np.asarray(cg, float)
    N, K = G.shape; m = int(np.clip(m, 0, K))
    order_g = np.argsort(-G, axis=1, kind="stable")
    if m <= 1:
        return order_g
    head = order_g[:, :m]
    Gh = np.take_along_axis(G, head, axis=1)
    nh = np.take_along_axis(n, head, axis=1)
    mh = np.take_along_axis(mc, head, axis=1)
    sh = np.take_along_axis(sp, head, axis=1)
    rho = nh / np.maximum(mh, 1.0)
    L = cfg.w_inlier_count * safe.row_minmax(np.log1p(nh)) + cfg.w_inlier_ratio * rho
    SL = L * (cfg.gamma_spatial + (1.0 - cfg.gamma_spatial) * sh)
    p, ent = safe.row_softmax_entropy(SL, cfg.softmax_temperature)
    order_l = np.argsort(-SL, axis=1, kind="stable")
    q1 = np.take_along_axis(p, order_l[:, :1], axis=1)[:, 0]
    sorted_sl = np.take_along_axis(SL, order_l, axis=1)
    span = sorted_sl[:, 0] - sorted_sl[:, -1]
    dl = np.divide(sorted_sl[:, 0] - sorted_sl[:, 1], span,
                   out=np.zeros(N, dtype=float), where=span > 1e-12)
    il = np.take_along_axis(safe.row_minmax(np.log1p(nh)), order_l[:, :1], axis=1)[:, 0]
    rl = np.take_along_axis(rho, order_l[:, :1], axis=1)[:, 0]
    b = cfg.local_reliability_weights
    cl = b[0]*q1 + b[1]*dl + b[2]*il + b[3]*rl + b[4]*(1.0-ent)
    lam = np.clip(cg/(cg+cl+cfg.epsilon), cfg.lambda_min, cfg.lambda_max)
    methods = [Gh, L, .7*Gh+.3*L, .7*Gh+.3*SL,
               lam[:, None]*Gh+(1-lam)[:, None]*L,
               lam[:, None]*Gh+(1-lam)[:, None]*SL]
    ranks = [safe.row_ranks_desc(x) for x in methods]
    rrf = sum(1.0/(cfg.rrf_k+r) for r in ranks)
    tk = np.zeros_like(Gh)
    for r in ranks:
        for cutoff in cfg.topk_support_cutoffs:
            tk += (r <= cutoff)*(1.0-(r-1.0)/cutoff)
    adaptive = methods[-1]
    if cfg.normalize_fusion_terms:
        adaptive, rrf, tk = map(safe.row_minmax, (adaptive, rrf, tk))
    w = cfg.fuf_weights
    fused = w[0]*adaptive+w[1]*rrf+w[2]*tk
    head_rank = np.take_along_axis(head, np.argsort(-fused, axis=1, kind="stable"), axis=1)
    return np.concatenate((head_rank, order_g[:, m:]), axis=1)

def assert_ranker(safe, cfg):
    """CPU-only replay of reference scorer and paid-head invariants."""
    rng = np.random.default_rng(20261206)
    N, K = 128, 100
    G = np.sort(rng.uniform(size=(N,K)),axis=1)[:, ::-1]
    G[:8] = .5  # stable global ties
    n = rng.integers(0,150,size=(N,K))
    mc = n + rng.integers(0,100,size=(N,K))
    sp = rng.uniform(size=(N,K))
    n[:4]=0; mc[:4]=0; sp[:4]=0
    cg = rng.uniform(size=N)
    order_g = np.argsort(-G,axis=1,kind='stable')
    for m in (0,1,2,5,10,20,50,100):
        ranks=frozen_full_rank(G,n,mc,sp,cg,m,cfg,safe)
        top=safe.budget_safe_top1(G,n,mc,sp,cg,m,cfg)
        np.testing.assert_array_equal(ranks[:,0],top)
        np.testing.assert_array_equal(np.sort(ranks,axis=1),np.broadcast_to(np.arange(K),(N,K)))
        np.testing.assert_array_equal(ranks[:,m:],order_g[:,m:])
        if m:
            np.testing.assert_array_equal(np.sort(ranks[:,:m],axis=1),np.sort(order_g[:,:m],axis=1))
    return N*8

def elapsed(t0):
    return (time.perf_counter_ns()-t0)/1e6

def retrieve(bench, ctx, ds, index, transform, ret, qp, slot, cv2):
    torch=ctx['torch']; qid=int(ret['query_indices'][qp])
    torch.manual_seed(base.ORDER_SEED+int(slot))
    cv2.setRNGSeed(base.ORDER_SEED+int(slot))
    desc=bench._model_descriptor(ctx['bo_q'],ds.query_paths[qid],transform,ctx['device'],torch)
    D,I=index.search(np.ascontiguousarray(desc[None,:],dtype=np.float32),100)
    d=np.sqrt(np.maximum(D[0],0)).astype(np.float64)
    c=I[0].astype(np.int64)
    return qid,d,c

def final_ranking(bench, ctx, ds, cache, qid, d, cand, budget, slot, cv2):
    from vprbudget.scoring import global_score,global_reliability
    torch=ctx['torch']; cfg=ctx['cfg']; safe=ctx['safe']
    torch.manual_seed(base.ORDER_SEED+int(slot))
    cv2.setRNGSeed(base.ORDER_SEED+int(slot))
    G=global_score(d,cfg.beta_global)
    cg=global_reliability(d,cfg.softmax_temperature,cfg.global_reliability_weights)
    # Intercept exactly the first scorer invocation in the verified pipeline.
    # Other invocations are historical unpaid-evidence perturbation checks.
    # The reference helper on disk is not changed.
    original=safe.budget_safe_top1
    captured=[]
    def ranking_first(*args,**kwargs):
        if captured:
            return original(*args,**kwargs)
        r=frozen_full_rank(*args,**kwargs,safe=safe)
        captured.append(r)
        return r[:,0]
    safe.budget_safe_top1=ranking_first
    try:
        best,_=bench._query_local_pipeline(ds.query_paths[qid],cand,ds,int(budget),ctx,G,cg,cache,'prebuilt')
    finally:
        safe.budget_safe_top1=original
    if len(captured)!=1 or int(captured[0][0,0])!=int(best):
        raise RuntimeError('Full-ranking path did not reproduce the reference top-1')
    final_ids=cand[captured[0][0]].tolist()
    bench._sync(torch)
    return final_ids

def measure_policy(policy, order, bench, ctx, ds, index, transform, ret,
                   positions, cache, cv2, spec_sha):
    """Time from simultaneous submission before *any* measured query retrieval."""
    if policy not in POLICIES: raise ValueError(policy)
    n=len(positions)
    torch=ctx['torch']
    rows=[]; retrieved={}; budget=None
    # No external output, disk checkpoints, or precomputed entropy assignments
    # influence the timed computation in this function.
    bench._sync(torch)
    t0=time.perf_counter_ns()
    def get(s):
        t_start=elapsed(t0)
        qid,d,c=retrieve(bench,ctx,ds,index,transform,ret,int(positions[s]),s,cv2)
        return qid,d,c,t_start,elapsed(t0)
    if policy=='entropy_budget':
        for s in order:
            retrieved[s]=get(s)
        dist=np.stack([retrieved[s][1] for s in range(n)])
        e=ctx['hist'].retrieval_entropy(dist,.10)
        mask=ctx['hist'].stable_top_fraction(e,.40,True)
        budget=np.where(mask,50,0)
        allocation_ready=elapsed(t0)
    else:
        allocation_ready=0.0
        budget=np.full(n,20 if policy=='uniform_m20' else 50,dtype=int)
    for ordinal,s in enumerate(order):
        qid,d,c,gstart,gready=retrieved[s] if policy=='entropy_budget' else get(s)
        local_start=elapsed(t0)
        final_ids=final_ranking(bench,ctx,ds,cache,qid,d,c,int(budget[s]),s,cv2)
        ready_ms=elapsed(t0)
        rows.append(dict(method=policy,query_slot=int(s),query_position=int(positions[s]),
                         query_index=int(qid),service_order=ordinal,arrival_ms=0.0,
                         retrieval_start_ms=gstart,retrieval_ready_ms=gready,
                         allocation_ready_ms=allocation_ready,local_start_ms=local_start,
                         submission_to_ranking_ms=ready_ms,budget=int(budget[s]),
                         verified_pairs=int(budget[s]),top1_candidate_identity=int(final_ids[0]),
                         live_candidates=c.tolist(),ranked_candidates=final_ids))
    # All output lists have now been materialized and every GPU operation
    # synchronized. The last ready event is the closed workload's makespan.
    wall=rows[-1]['submission_to_ranking_ms']
    for r in rows:  # checksum and validation intentionally after the clock
        cand=np.asarray(r['live_candidates'],dtype=np.int64)
        rank=np.asarray(r['ranked_candidates'],dtype=np.int64)
        r['live_top100_identity_sha256']=base.sha(cand.tobytes())
        r['ranked_top100_sha256']=base.sha(rank.tobytes())
    return dict(method=policy,spec_sha=spec_sha,allocation_ready_ms=allocation_ready,
                batch_wall_ms=wall,rows=rows)

def validate_policy(result, policy, spec_sha, order, positions, orig,
                    oldrows, frozen_candidates):
    assert result['method']==policy and result['spec_sha']==spec_sha
    rows=result['rows']; n=len(positions)
    assert len(rows)==n and [r['query_slot'] for r in rows]==list(order)
    last=0.; total=0
    for ordinal,r in enumerate(rows):
        s=r['query_slot']; b=int(orig.budget.iloc[s]) if policy=='entropy_budget' else 20 if policy=='uniform_m20' else 50
        ref=oldrows[(s,policy)]
        assert r['method']==policy and r['service_order']==ordinal
        assert r['query_position']==int(positions[s]) and r['query_index']==int(orig.query_index.iloc[s])
        assert r['query_index']==int(ref.query_index) and r['budget']==r['verified_pairs']==b==int(ref.budget)
        c=np.asarray(r['live_candidates'],dtype=np.int64)
        rank=np.asarray(r['ranked_candidates'],dtype=np.int64)
        assert c.shape==rank.shape==(100,) and len(np.unique(c))==100
        assert np.array_equal(c,frozen_candidates[s])
        assert r['live_top100_identity_sha256']==ref.live_top100_identity_sha256==base.sha(c.tobytes())
        assert r['ranked_top100_sha256']==base.sha(rank.tobytes())
        assert np.array_equal(np.sort(rank[:b]),np.sort(c[:b])) and np.array_equal(rank[b:],c[b:])
        assert int(rank[0])==r['top1_candidate_identity']==int(ref.top1_candidate_identity)
        t=[r[k] for k in ('arrival_ms','retrieval_start_ms','retrieval_ready_ms',
                           'allocation_ready_ms','local_start_ms','submission_to_ranking_ms')]
        assert np.isfinite(t).all() and t[0]==0 and 0<=t[1]<=t[2]<=t[4]<=t[5] and t[5]>last
        assert t[3]==result['allocation_ready_ms']
        if policy=='entropy_budget': assert t[2]<=t[3]<=t[4] and t[3]>0
        else: assert t[3]==0
        last=t[5]; total+=b
    assert total==(10000 if policy=='uniform_m50' else 4000)
    assert result['batch_wall_ms']==last
    return True

def run(workspace,pkg,scratch,run_label):
    import torch, cv2, faiss
    from datetime import datetime, timezone
    workspace=Path(workspace).resolve();pkg=Path(pkg).resolve()
    scratch=Path(scratch);scratch.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0)!=base.GPU:
        raise RuntimeError(f'{base.GPU} required. No substitute GPU.')
    parent=workspace/'entropybudget_R2_round2'
    olddir=parent/'code_B_direct_baidu_A100_v1'
    for name in ('RESULTS_STATUS.json','run_spec.json','frozen_calibration.json','original_a100_baidu.csv','direct_request_timings.csv'):
        if not (olddir/name).is_file():
            raise FileNotFoundError(f'Completed Code B file missing: {olddir/name}. Keep the completed original output folder intact.')
    oldspec=base.read_record(olddir/'run_spec.json')
    oldstat=base.read_record(olddir/'RESULTS_STATUS.json')
    oldcal=base.read_record(olddir/'frozen_calibration.json')
    oldsha=base.sha(base.canonical(oldspec))
    assert oldstat['status']=='PASS' and oldstat['n']==600 and oldsha==oldstat['run_spec_sha']==oldcal['spec_sha']
    assert oldspec['runner_sha']==base.file_sha(base.__file__), 'Code B runner fingerprint differs'
    assert oldspec['gpu']==base.GPU and oldstat['gpu']==base.GPU
    assert oldspec['cohort_sha']==base.file_sha(olddir/'original_a100_baidu.csv')
    # Require all 600 original per-request checkpoint records, not an altered summary.
    records=[]
    for p in sorted((olddir/'requests').glob('*.json')):
        r=base.read_record(p); assert r['spec_sha']==oldsha; records.append(r)
    assert len(records)==600
    od=pd.DataFrame(records); od_csv=pd.read_csv(olddir/'direct_request_timings.csv')
    pd.testing.assert_frame_equal(od[od_csv.columns].sort_values(['query_slot','method']).reset_index(drop=True),
                                  od_csv.sort_values(['query_slot','method']).reset_index(drop=True),
                                  check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-10)
    assert not od.duplicated(['query_slot','method']).any()
    oldrows={(int(r.query_slot),r.method):r for r in od.itertuples()}
    orig=pd.read_csv(olddir/'original_a100_baidu.csv')
    orig=orig[orig.method=='entropy_budget'].sort_values('query_slot').reset_index(drop=True)
    positions=orig.query_position.to_numpy(dtype=int)
    assert len(positions)==200 and np.array_equal(orig.query_slot,np.arange(200)) and orig.query_index.nunique()==200
    assert np.array_equal(orig.budget.to_numpy(),np.asarray(oldcal['budget']))
    assert np.sum(orig.budget==0)==120 and np.sum(orig.budget==50)==80
    candidates=np.asarray(oldcal['candidates'],dtype=np.int64);assert candidates.shape==(200,100)
    for s in range(200):
        for p in POLICIES:
            ref=oldrows[(s,p)]
            assert base.sha(candidates[s].tobytes())==ref.live_top100_identity_sha256
            assert int(ref.query_index)==int(orig.query_index.iloc[s])
    for p,hs in base.SOURCE_HASHES.items():
        if not (pkg/p).is_file() or base.file_sha(pkg/p) not in hs or base.file_sha(pkg/p)!=oldspec['source'][p]:
            raise RuntimeError('Historical source differs from Code B: '+p)
    sys.path.insert(0,str(pkg/'src'));import benchmark_e2e_resilient as bench
    from vprbudget.data import load_dataset
    assert np.array_equal(positions,bench._frozen_subsets(workspace,['baidu'],200,base.SEED)['baidu'])
    ds=load_dataset('baidu',workspace/'data_external_q1_v3',manifest_dir=workspace/'entropybudget_e2e_persistent_runs'/'dataset_manifests')
    ret_path=workspace/'q1_external_confirmatory_v3/boq-dinov2/retrieval/baidu.npz'
    with np.load(ret_path,allow_pickle=False) as z:ret={k:z[k].copy() for k in z.files}
    assert base.file_sha(ret_path)==oldspec['ret_sha'] and np.array_equal(ret['query_indices'][positions],orig.query_index.to_numpy())
    assert ret['candidates'].shape==(3208,100) and ds.n_database==5207
    config=pkg/'internal_provenance/config_q1_external_superpoint_v3.json'
    assert base.file_sha(config)==oldspec['config']
    stage=bench._stage_local_queries(ds,ret,positions,scratch)
    assert stage['content_manifest_sha256']==oldspec['image_manifest_sha']
    localweights=Path.home()/'.cache/torch/hub/checkpoints'
    persistentweights=parent/'persistent_model_weights'
    base.preload_weights(persistentweights,localweights)
    ctx=bench._load_models_and_sources(pkg,workspace);cfg=ctx['cfg']
    base.persist_weights(persistentweights,localweights)
    assert base.WEIGHTS==oldspec['weights']
    provenance=ctx['boq_provenance']
    assert provenance['repository_commit']==oldspec['boq_commit']
    assert provenance['hubconf_sha256']=='26d1cd9f1bd12b1f407b2441b7dae37223e7d0e59435ad88abebef813d7b1d2b'
    env=bench._env_info(workspace,cfg,ctx['bo_q'],provenance)
    assert env['lightglue_commit']==oldspec['lightglue_commit']
    shards=bench._shard_dirs(workspace,'baidu')
    assert {p.name:base.file_sha(p) for p in shards}==oldspec['shards']
    rank_checks=assert_ranker(ctx['safe'],cfg)
    # Reuse Code B's live-gallery union only to stage galleries. Never reuse its
    # cached query distances or entropy assignments for the measured inference.
    master=workspace/'entropybudget_e2e_gallery_local_cache'
    local=scratch/'gallery_cache'
    bench._assert_cache_coverage(ds,master,cfg,candidates,'B2 existing Code B gallery')
    base.parallel_mirror(bench,ds,candidates,cfg,master,local)
    index,_=bench._make_faiss_index(shards,ds.n_database)
    transform=ctx['hist'].official_input_transform()
    order=list(range(200)); random.Random(base.ORDER_SEED).shuffle(order)
    method_order=list(POLICIES);random.Random(base.ORDER_SEED+1).shuffle(method_order)
    current={k:env[k] for k in ('torch','cuda','cv2','faiss','numpy','python','cpu_threads')}
    current['driver']=env.get('gpu_driver')
    same_env=all(current[k]==oldspec.get(k) for k in current)
    if not same_env:
        print('NOTICE: Software differs from Code B; treat all B2 policies as a separate same-A100 experiment. Do not pool B and B2 absolute latencies.',flush=True)
    assert run_label.replace('_','').replace('-','').isalnum()
    out=parent/f'code_B2_batch_inclusive_baidu_A100_{run_label}'
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(code_B_spec_sha=oldsha,code_B_direct_csv_sha=base.file_sha(olddir/'direct_request_timings.csv'),
              code_B_calibration_sha=base.file_sha(olddir/'frozen_calibration.json'),
              code_B_runner_sha=base.file_sha(base.__file__),code_B2_runner_sha=base.file_sha(__file__),
              gpu=base.GPU,environment=current,software_matches_Code_B=same_env,
              original_inputs=oldspec['source'],config=oldspec['config'],weights=oldspec['weights'],
              order=order,method_order=method_order,order_seed=base.ORDER_SEED,
              ranker_cpu_preflight_comparisons=rank_checks,scope=SCOPE)
    if (out/'run_spec.json').exists() and base.read_record(out/'run_spec.json')!=spec:
        raise RuntimeError('B2 run specification changed. Never mix timing data. Use an unused --run-label for a fresh all-policy session.')
    base.same_or_write(out/'run_spec.json',spec);spec_sha=base.sha(base.canonical(spec))
    print('B2 preflight PASS | ranker comparisons:',rank_checks,'| policy order:',method_order,flush=True)
    outcomes=[]
    for method in method_order:
        file=out/f'{method}_complete_workload.json'
        if file.is_file():
            result=base.read_record(file)
            validate_policy(result,method,spec_sha,order,positions,orig,oldrows,candidates)
            print('Reusing complete verified policy:',method,flush=True)
        else:
            bench._warm_query_storage(ds,ret,positions)
            warm=bench._hardware_warmup(ctx,ds,ret,positions,index,cfg,local,'prebuilt',20)
            print('Starting uninterrupted policy:',method,'| warmup:',warm,flush=True)
            started=datetime.now(timezone.utc).isoformat()
            result=measure_policy(method,order,bench,ctx,ds,index,transform,ret,positions,local,cv2,spec_sha)
            result.update(started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),warmup=warm)
            validate_policy(result,method,spec_sha,order,positions,orig,oldrows,candidates)
            base.save_record(file,result)
            print('Validated complete policy:',method,'wall seconds',round(result['batch_wall_ms']/1e3,3),flush=True)
        outcomes.append(result)
    rows=[]; summary=[]
    for method in POLICIES:
        result=next(x for x in outcomes if x['method']==method)
        r=result['rows']; v=np.array([x['submission_to_ranking_ms'] for x in r],dtype=float)
        # Keep full rankings in checksummed policy JSON; compact CSV for analysis.
        rows.extend({k:v for k,v in x.items() if k not in ('live_candidates','ranked_candidates')} for x in r)
        summary.append(dict(method=method,n=len(r),mean_depth=float(np.mean([x['budget'] for x in r])),
                            verified_pairs=sum(x['verified_pairs'] for x in r),
                            allocation_ready_ms=result['allocation_ready_ms'],
                            mean_response_ms=float(v.mean()),median_response_ms=float(np.median(v)),
                            p95_response_ms=float(np.quantile(v,.95)),batch_wall_ms=result['batch_wall_ms'],
                            first_response_ms=float(v.min()),last_response_ms=float(v.max())))
    df=pd.DataFrame(rows);sdf=pd.DataFrame(summary)
    assert len(df)==600 and not df.duplicated(['method','query_slot']).any()
    assert sdf.verified_pairs.tolist()==[4000,4000,10000]
    base.atomic(out/'batch_inclusive_query_timings.csv',df.to_csv(index=False).encode())
    base.atomic(out/'batch_inclusive_summary.csv',sdf.to_csv(index=False).encode())
    base.save_record(out/'RESULTS_STATUS.json',dict(status='PASS',n=600,complete_policy_runs=3,gpu=base.GPU,
                    run_spec_sha=spec_sha,code_B_spec_sha=oldsha,all_top100_and_top1_match_Code_B=True,
                    allocation_inside_timing=True,actual_full_rankings=True,all_queries_submitted_at_t0=True,
                    continuous_batch_wall_clock=True,software_matches_Code_B=same_env,
                    ranker_cpu_preflight_comparisons=rank_checks,scope=SCOPE))
    target=parent/f'Code_B2_R2_Baidu_A100_BATCH_Inclusive_{run_label}_results.zip'
    tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and not p.name.endswith('.tmp'): z.write(p,p.name)
        z.write(Path(__file__),'code_b2.py')
        z.write(Path(base.__file__),'code_b.py')
    with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
    os.replace(tmp,target)
    print(sdf.to_string(index=False));print('PASS | Return just:',target,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--workspace',required=True)
    cli.add_argument('--package-root',required=True)
    cli.add_argument('--scratch',default='/content/entropybudget_R2_direct_baidu')
    cli.add_argument('--run-label',default='v1')
    a=cli.parse_args(); run(a.workspace,a.package_root,a.scratch,a.run_label)
