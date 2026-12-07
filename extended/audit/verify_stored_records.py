from pathlib import Path
import pandas as pd, numpy as np, json, hashlib, zipfile
A=Path('audit/A'); B=Path('audit/B')
def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def record(p):
    x=json.loads(Path(p).read_text()); assert x['sha256']==sha(canonical(x['payload'])),p;return x['payload']
def verify_runner(path,executed_sha):
    path=Path(path)
    row=json.loads(Path('verified/runner_fingerprints.json').read_text())[path.as_posix()]
    assert row['executed_source_sha256']==executed_sha
    assert sha(path.read_bytes())==row['distributed_source_sha256']
    if row['change'].startswith('None'):
        assert row['distributed_source_sha256']==executed_sha

aspec=json.loads((A/'run_spec.json').read_text()); astat=json.loads((A/'RESULTS_STATUS.json').read_text())
assert sha(json.dumps(aspec,sort_keys=True).encode())==astat['run_spec_sha']
verify_runner(A/'code_a.py',aspec['source_sha'])
assert sha((A/'query_order_audit.csv').read_bytes())==aspec['order_sha']
q=pd.read_csv(A/'query_order_audit.csv'); n=aspec['counts']; assert len(q)==36864; assert q.groupby('dataset').size().to_dict()==n
assert not q.duplicated(['dataset','query_index']).any()
for ds,g in q.groupby('dataset'):
    assert np.array_equal(g.ordered_position,np.arange(n[ds]))
    if ds in ('nordland','st_lucia'):assert not g.capture_frame.isna().any() and g.capture_frame.is_monotonic_increasing and g.capture_frame.nunique()==len(g)
    else:assert g.capture_frame.isna().all()
df=pd.read_csv(A/'all_contrasts.csv')
mc=pd.read_csv(A/'manuscript_contrasts.csv')
assert len(df)==132 and len(mc)==24
assert not df.duplicated(['scenario','group','contrast']).any()
assert set(df.scenario)==set(aspec['scenarios']) and (df.replicates==20000).all()
assert np.isfinite(df[['point_pp','ci_low_pp','ci_high_pp','bootstrap_mean_pp']]).all().all() and (df.ci_low_pp<=df.ci_high_pp).all()
pd.testing.assert_frame_equal(df[df.group.isin(['primary','external'])].reset_index(drop=True),mc)
assert (df.groupby(['group','contrast']).point_pp.nunique()==1).all()
primary=[k for k in n if k not in ('nordland','st_lucia','baidu')]
external=['nordland','st_lucia','baidu']
for scenario in aspec['scenarios']:
    for group,ds in [('primary',primary),('external',external)]:
        for c in df.contrast.unique():
            sel=df[(df.scenario==scenario)&(df.contrast==c)]
            sub=sel[sel.group.isin(ds)]; row=sel[sel.group==group].iloc[0]
            assert row.n_physical_queries==sum(n[x] for x in ds)
            assert np.isclose(np.average(sub.point_pp,weights=sub.n_physical_queries),row.point_pp,atol=1e-11)
            assert np.isclose(np.average(sub.bootstrap_mean_pp,weights=sub.n_physical_queries),row.bootstrap_mean_pp,atol=1e-11)
print("A: archive integrity, recorded source/distributed-copy SHA, order SHA, spec SHA, 36,864 unique queries, 132 complete contrast rows, 24 manuscript rows, scenario point consistency, weighted means PASS.")
print("A: exact frozen outcome inputs and ordered manifest are supplied in audit/replay_inputs; the independent bootstrap replay is run separately.")
for group in ('primary','external'):
    print(group)
    print(mc[mc.group==group][['scenario','contrast','point_pp','ci_low_pp','ci_high_pp']].to_string(index=False,float_format=lambda x:f'{x:+.4f}'))
bspec=record(B/'run_spec.json'); bstat=record(B/'RESULTS_STATUS.json'); cal=record(B/'frozen_calibration.json'); bsha=sha(canonical(bspec))
assert bstat['run_spec_sha']==bsha==cal['spec_sha']
verify_runner(B/'code_b.py',bspec['runner_sha'])
assert sha((B/'original_a100_baidu.csv').read_bytes())==bspec['cohort_sha']
cand=np.array(cal['candidates'],dtype=np.int64)
ent=np.array(cal['entropy']);bud=np.array(cal['budget'])
assert cand.shape==(200,100);assert len(ent)==200 and len(bud)==200 and (bud==50).sum()==80 and (bud==0).sum()==120
assert np.array_equal(bud,50*((ent>cal['threshold'])|((ent==cal['threshold'])&(np.arange(200)>=cal['tie_slot']))))
old=pd.read_csv(B/'original_a100_baidu.csv').sort_values(['query_slot','method'])
raw=pd.read_csv(B/'direct_request_timings.csv').sort_values(['query_slot','method'])
rfiles=sorted((B/'requests').glob('*.json'))
assert len(rfiles)==600
recs=[record(p) for p in rfiles]
rr=pd.DataFrame(recs).sort_values(['query_slot','method'])
assert len(rr)==600==len(raw) and not rr.duplicated(['query_slot','method']).any()
pd.testing.assert_frame_equal(rr[raw.columns].reset_index(drop=True),raw.reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-10)
assert (rr.spec_sha==bsha).all()
assert np.isfinite(raw.direct_request_ms).all() and (raw.direct_request_ms>0).all()
assert np.array_equal(raw.query_slot,old.query_slot) and np.array_equal(raw.query_position,old.query_position) and np.array_equal(raw.query_index,old.query_index) and np.array_equal(raw.method,old.method) and np.array_equal(raw.budget,old.budget) and (raw.budget==raw.verified_pairs).all()
assert set(raw.method)=={'uniform_m20','entropy_budget','uniform_m50'} and raw.groupby('method').size().to_dict()=={'uniform_m20':200,'entropy_budget':200,'uniform_m50':200}
assert raw.groupby('query_slot').query_index.nunique().eq(1).all() and raw.query_index.nunique()==200
assert raw.groupby('query_slot').live_top100_identity_sha256.nunique().eq(1).all()
assert np.array_equal(raw.live_top100_identity_sha256,old.live_top100_identity_sha256)
assert all(sha(cand[int(r.query_slot)].tobytes())==r.live_top100_identity_sha256 for r in raw.itertuples())
assert all(cand[int(r.query_slot),int(r.top1_candidate_position)]==r.top1_candidate_identity for r in raw.itertuples())
assert all(0<=r.top1_candidate_position<max(1,r.budget) for r in raw.itertuples())
assert raw.groupby('method').verified_pairs.sum().to_dict()=={'uniform_m20':4000,'entropy_budget':4000,'uniform_m50':10000}
print("\nB: 600/600 checkpoint JSON digests, run spec, calibration, original CSV, recorded source/distributed-copy SHA, matched 200-query cohort, all 600 live top-100 hashes match historical records and same within triplets, all budgets, candidate identities/paid prefix, CSV readback PASS.")
sm=pd.read_csv(B/'direct_request_summary.csv').set_index('method')
for m,g in raw.groupby('method'):
    v=g.direct_request_ms.to_numpy()
    s=np.array([200,g.budget.mean(),g.verified_pairs.sum(),v.mean(),np.median(v),np.quantile(v,.95),v.min(),v.max()])
    np.testing.assert_allclose(s,sm.loc[m],rtol=1e-12,atol=1e-10)
print(sm.to_string(float_format=lambda x:f'{x:.3f}'))
print("\nB direct versus original top1 output identity (per method):")
raw=raw.reset_index(drop=True);old=old.reset_index(drop=True)
raw['old_top1_same']=raw.top1_candidate_identity==old.top1_candidate_identity
print(raw.groupby('method').old_top1_same.agg(['sum','count']))
def stats(t):
    return dict(mean=np.mean(t),median=np.median(t),p95=np.quantile(t,.95),min=np.min(t),max=np.max(t))
print("\nB entropy budget branches (ms):")
for b,g in raw[raw.method=='entropy_budget'].groupby('budget'):
    print("depth",b,"n",len(g),stats(g.direct_request_ms))
print("\nB relative differences:")
e=sm.loc['entropy_budget'];m20=sm.loc['uniform_m20'];m50=sm.loc['uniform_m50']
for m,g in [('vs uniform20',m20),('vs uniform50',m50)]:
    print(m,"mean diff",e.mean_ms-g.mean_ms,"mean % difference",100*(e.mean_ms/g.mean_ms-1),"median % difference",100*(e.median_ms/g.median_ms-1),"p95 ratio",e.p95_ms/g.p95_ms,"p95 % difference",100*(e.p95_ms/g.p95_ms-1))
print("\nB window summary:", bstat)
pivot=raw.pivot(index='query_slot',columns='method',values='direct_request_ms')
# Exploratory paired, query-level bootstrap conditional on fixed cohort/allocations; not an original preregistration.
rng=np.random.default_rng(20261206); ix=rng.integers(0,len(pivot),size=(20000,len(pivot)))
for method in ['uniform_m20','uniform_m50']:
    diff=(pivot.entropy_budget-pivot[method]).to_numpy()
    ci=np.quantile(diff[ix].mean(axis=1),[.025,.975])
    print("exploratory paired mean (ms) entropy minus",method,":",diff.mean(),ci)
