"""Independent CPU integrity and numerical replay audit of returned A100 B2.
Does not execute the benchmarking scripts or perform GPU inference."""
from pathlib import Path
import hashlib,json,zipfile,random,datetime,math
import numpy as np,pandas as pd
A=Path('audit/B'); B=Path('audit/B2')
def sha(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):return sha(p.read_bytes())
def canonical(o):return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def record(p):
    raw=json.loads(p.read_text())
    assert set(raw)=={'payload','sha256'},p
    assert sha(canonical(raw['payload']))==raw['sha256'],p
    return raw['payload'],raw['sha256']
def verify_runner(path,executed_sha):
    path=Path(path)
    row=json.loads(Path('verified/runner_fingerprints.json').read_text())[path.as_posix()]
    assert row['executed_source_sha256']==executed_sha
    assert sha(path.read_bytes())==row['distributed_source_sha256']
    if row['change'].startswith('None'):
        assert row['distributed_source_sha256']==executed_sha

archive_digests=json.loads(Path('verified/original_archive_digests.json').read_text())
print('RECORDED ORIGINAL ARCHIVE SHA256:',archive_digests)
bs,bs_sha=record(A/'run_spec.json')
bst,_=record(A/'RESULTS_STATUS.json')
cal,_=record(A/'frozen_calibration.json')
spec,sp_sha=record(B/'run_spec.json')
st,st_sha=record(B/'RESULTS_STATUS.json')
assert st['status']=='PASS' and st['complete_policy_runs']==3 and st['n']==600
assert st['run_spec_sha']==sp_sha and st['code_B_spec_sha']==spec['code_B_spec_sha']==bs_sha
assert bst['status']=='PASS' and bst['run_spec_sha']==bs_sha
for k in ('all_top100_and_top1_match_Code_B','allocation_inside_timing','actual_full_rankings','all_queries_submitted_at_t0','continuous_batch_wall_clock','software_matches_Code_B'):
    assert st[k] is True,k
assert spec['scope']==st['scope']
assert spec['gpu']==bs['gpu']==st['gpu']=='NVIDIA A100-SXM4-40GB'
assert spec['software_matches_Code_B'] is True
assert all(spec['environment'][k]==bs[k] for k in spec['environment'])
assert spec['config']==bs['config'] and spec['weights']==bs['weights'] and spec['original_inputs']==bs['source']
verify_runner(B/'code_b2.py',spec['code_B2_runner_sha'])
assert spec['code_B_runner_sha']==bs['runner_sha']
verify_runner(B/'code_b.py',spec['code_B_runner_sha'])
verify_runner(A/'code_b.py',bs['runner_sha'])
assert sha_file(B/'code_b.py')==sha_file(A/'code_b.py')
assert sha_file(A/'frozen_calibration.json')==spec['code_B_calibration_sha']
assert sha_file(A/'direct_request_timings.csv')==spec['code_B_direct_csv_sha']
assert sha_file(A/'original_a100_baidu.csv')==bs['cohort_sha']
assert cal['spec_sha']==bs_sha and st['ranker_cpu_preflight_comparisons']==spec['ranker_cpu_preflight_comparisons']==1024
policies=['uniform_m20','entropy_budget','uniform_m50']
order=list(range(200)); random.Random(spec['order_seed']).shuffle(order)
method_order=policies.copy();random.Random(spec['order_seed']+1).shuffle(method_order)
assert order==spec['order'] and method_order==spec['method_order']
print('RUN SPECS:',sp_sha,'all source, config, weights, reference, environment and checksum links verified.')
ref=pd.read_csv(A/'direct_request_timings.csv')
assert len(ref)==600 and not ref.duplicated(['method','query_slot']).any()
ref={(r.method,int(r.query_slot)):r for r in ref.itertuples(index=False)}
hist=pd.read_csv(A/'original_a100_baidu.csv')
orig=hist[hist.method=='entropy_budget'].sort_values('query_slot').reset_index(drop=True)
cands=np.asarray(cal['candidates'],np.int64);budgets=np.array(cal['budget'],np.int64)
assert cands.shape==(200,100) and np.array_equal(budgets,orig.budget) and np.array_equal(orig.query_slot,np.arange(200))
assert (budgets==0).sum()==120 and (budgets==50).sum()==80 and sum(budgets)==4000
records={}; rows_all=[]; computed=[]; details={}
time_keys=('arrival_ms','retrieval_start_ms','retrieval_ready_ms','allocation_ready_ms','local_start_ms','submission_to_ranking_ms')
prev_finish=None
for method in method_order:
    rec,_=record(B/(method+'_complete_workload.json'))
    assert rec['spec_sha']==sp_sha and rec['method']==method
    assert rec['warmup']['warmup_queries']==rec['warmup']['matching_pairs']==20
    start=datetime.datetime.fromisoformat(rec['started_utc'])
    finish=datetime.datetime.fromisoformat(rec['finished_utc'])
    if prev_finish is not None:assert start>=prev_finish
    prev_finish=finish
    clock_delta=(finish-start).total_seconds()*1000
    assert clock_delta>=rec['batch_wall_ms']-50
    assert abs(clock_delta-rec['batch_wall_ms'])<1000, (method,clock_delta,rec['batch_wall_ms'])
    rr=rec['rows'];records[method]=rr
    assert len(rr)==200 and [r['service_order'] for r in rr]==list(range(200))
    assert [r['query_slot'] for r in rr]==order
    prev_ready=prev_retrieval=0
    total=0
    for ordinal,r in enumerate(rr):
        s=int(r['query_slot']);b=int(budgets[s]) if method=='entropy_budget' else int(method.split('m')[-1])
        assert r['method']==method and r['query_position']==int(orig.query_position[s])
        assert r['query_index']==int(orig.query_index[s]) and r['budget']==r['verified_pairs']==b
        c=np.asarray(r['live_candidates'],np.int64);rank=np.asarray(r['ranked_candidates'],np.int64)
        assert len(np.unique(c))==len(np.unique(rank))==100
        assert np.array_equal(c,cands[s])
        assert r['live_top100_identity_sha256']==sha(c.tobytes())==ref[method,s].live_top100_identity_sha256
        assert r['ranked_top100_sha256']==sha(rank.tobytes())
        assert set(rank[:b])==set(c[:b]) and np.array_equal(rank[b:],c[b:])
        assert rank[0]==r['top1_candidate_identity']==ref[method,s].top1_candidate_identity
        assert ref[method,s].budget==b and ref[method,s].query_index==r['query_index']
        arr,rs,rrdy,ar,ls,done=[float(r[k]) for k in time_keys]
        assert all(math.isfinite(x) for x in (arr,rs,rrdy,ar,ls,done))
        assert arr==0 and 0<=rs<=rrdy<=ls<=done and done>prev_ready
        assert ar==rec['allocation_ready_ms']
        if method=='entropy_budget':
            assert prev_retrieval<=rs<=rrdy<=ar<=ls and prev_ready<=ls and ar>0
        else:
            assert ar==0 and prev_ready<=rs
        prev_retrieval=rrdy;prev_ready=done;total+=b
        rows_all.append({k:v for k,v in r.items() if k not in ('live_candidates','ranked_candidates')})
    assert total==(10000 if method=='uniform_m50' else 4000)
    v=np.array([r['submission_to_ranking_ms'] for r in rr],float)
    assert rec['batch_wall_ms']==v[-1]
    computed.append(dict(method=method,n=200,mean_depth=total/200,verified_pairs=total,
                        allocation_ready_ms=rec['allocation_ready_ms'],mean_response_ms=float(v.mean()),
                        median_response_ms=float(np.median(v)),p95_response_ms=float(np.quantile(v,.95)),
                        batch_wall_ms=rec['batch_wall_ms'],first_response_ms=float(v.min()),last_response_ms=float(v.max())))
    details[method]=dict(policy_clock_ms=clock_delta,clock_minus_makespan_ms=clock_delta-rec['batch_wall_ms'],
                         total_retrieval_s=sum(r['retrieval_ready_ms']-r['retrieval_start_ms'] for r in rr)/1000,
                         total_local_s=sum(r['submission_to_ranking_ms']-r['local_start_ms'] for r in rr)/1000,
                         latest_retrieval_ready_s=max(r['retrieval_ready_ms'] for r in rr)/1000,
                         allocation_ready_s=rec['allocation_ready_ms']/1000)
    print(method,'PASS: 200 candidate sets, paid-prefix rankings, top-1 identities, allocation and monotonic clocks; elapsed vs recorded gap ms',round(details[method]['clock_minus_makespan_ms'],4))
raw=pd.read_csv(B/'batch_inclusive_query_timings.csv')
calc=pd.DataFrame(rows_all)
assert len(raw)==len(calc)==600 and not raw.duplicated(['method','query_slot']).any()
pd.testing.assert_frame_equal(calc[raw.columns].sort_values(['method','query_slot']).reset_index(drop=True),raw.sort_values(['method','query_slot']).reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-8)
tab=pd.DataFrame(computed).set_index('method').loc[policies]
orig_summary=pd.read_csv(B/'batch_inclusive_summary.csv').set_index('method').loc[policies]
pd.testing.assert_frame_equal(tab[orig_summary.columns],orig_summary,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-8)
print('All 600 CSV rows and every summary number independently reproduced from all three checksummed workload files.')
print(tab.to_string())
# Meaningful comparisons are within protocol; report no inferential claim
# from a single queued cohort.
metrics=['mean_response_ms','median_response_ms','p95_response_ms','batch_wall_ms','first_response_ms']
contrasts={}
for comparator in ('uniform_m20','uniform_m50'):
    a=tab.loc['entropy_budget'];b=tab.loc[comparator]
    diffs={k:dict(difference_s=float((a[k]-b[k])/1000),relative_percent=float((a[k]/b[k]-1)*100)) for k in metrics}
    contrasts[comparator]=diffs
    print('Adaptive vs',comparator,json.dumps(diffs,indent=2))
print('TIMING_DECOMPOSITION_DIAGNOSTIC',json.dumps(details,indent=2))
print('TOTAL measured workload seconds',tab.batch_wall_ms.sum()/1000)
report={'status':'PASS_INDEPENDENT_CPU_AUDIT','run_spec_sha256':sp_sha,'status_sha256':st_sha,
        'zip_sha256':archive_digests['Code_B2_R2_Baidu_A100_BATCH_Inclusive_v1_results.zip'],'original_code_B_spec_sha256':bs_sha,'gpu':spec['gpu'],
        'environment':spec['environment'],'n':600,'paid_prefix_rankings':600,'top100_exact_vs_Code_B':600,
        'top1_exact_vs_Code_B':600,'budget_exact_vs_Code_B':600,'validated_complete_policy_runs':3,
        'summary_records':tab.reset_index().to_dict(orient='records'),'contrasts':contrasts,'diagnostics':details,
        'scope':spec['scope']}
Path('audit/B2_independent_audit.json').write_text(json.dumps(report,indent=2)+'\n')
tab.reset_index().to_csv('audit/B2_verified_summary.csv',index=False)
