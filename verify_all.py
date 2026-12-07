#!/usr/bin/env python3
"""Offline stored-evidence verification for the complete release."""
from pathlib import Path
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(p,args):
 env=dict(os.environ,MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
 subprocess.run([sys.executable,*args],cwd=p,check=True,env=env)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--extended-only", action="store_true", help="Verify integrity, frozen inputs, all 132 new bootstrap results, and all 1,200 additional timing records; skip the longer historical numerical replay.")
args=parser.parse_args()
# Verify the immutable release before any replay.
run(ROOT,['scripts/verify_release.py','--check-inventory'])
for n,h in json.loads((ROOT/'extended/verified/v1_config_fingerprints.json').read_text()).items():
 assert sha(ROOT/n)==h,n
print('PASS: complete release inventory and three archived configuration fingerprints.',flush=True)
with tempfile.TemporaryDirectory(prefix='entropybudget_replay_') as td:
 p=Path(td)/'replay';shutil.copytree(ROOT,p,ignore=shutil.ignore_patterns('.git','__pycache__','*.pyc'))
 hist=p; p=p/'extended'
 if not args.extended_only:
  for n in ['tests/smoke_authentic_subset.py','tests/test_drivefs_manifest_and_local_staging.py','scripts/reproduce_a100_table.py','scripts/reproduce_compact_retrieval_audit.py','tests/audit_authentic.py']:
   run(hist,[n])
  run(hist,['analysis/calibration_and_utility/analysis/run_phase_a.py'])
  run(hist,['analysis/calibration_and_utility/analysis/run_phase_b.py'])
  run(hist,['analysis/calibration_and_utility/analysis/run_phase_b_temperature.py'])
  run(hist,['scripts/verify_release.py','--check-tables'])
 spec=json.loads((p/'audit/A/run_spec.json').read_text())
 for n,h in spec['inputs'].items():assert sha(p/'audit/replay_inputs'/n)==h,n
 qnames=sorted(Path(x.strip()).name for x in (p/'audit/replay_inputs/all_images_paths.txt').read_text().splitlines() if '/queries/' in x)
 capture=[re.search(r'@(\d{6}_\d{4})_(\d+)@',x) for x in qnames]
 assert len(qnames)==len(set(qnames))==1464 and all(capture)
 assert len({x.group(1) for x in capture})==1
 frame=np.array([int(x.group(2)) for x in capture]);assert len(np.unique(frame))==1464
 order=np.argsort(frame,kind='stable')
 o=pd.read_csv(p/'audit/A/query_order_audit.csv').query('dataset=="st_lucia"').sort_values('ordered_position')
 assert np.array_equal(o.query_index.to_numpy(),order) and np.array_equal(o.capture_frame.to_numpy(),frame[order])
 print('PASS: original correctness inputs and all recovered St Lucia capture identities.',flush=True)
 for n in ['verify_stored_records.py','replay_a.py','verify_batch_rankings.py']:
  run(p,['audit/'+n])
 for n in ['replayed_a.csv','B2_verified_summary.csv']:
  pd.testing.assert_frame_equal(pd.read_csv(p/'audit'/n),pd.read_csv(p/'verified'/n),check_dtype=False,rtol=1e-12,atol=1e-10)
 a=json.loads((p/'audit/replayed_h2.json').read_text());b=json.loads((p/'verified/replayed_h2.json').read_text())
 assert a.keys()==b.keys() and all(abs(a[k]-b[k])<1e-10 for k in a)
 a=json.loads((p/'audit/B2_independent_audit.json').read_text());b=json.loads((p/'verified/B2_independent_audit.json').read_text())
 assert a['status']==b['status']=='PASS_INDEPENDENT_CPU_AUDIT' and a['run_spec_sha256']==b['run_spec_sha256']
 assert a['top100_exact_vs_Code_B']==a['top1_exact_vs_Code_B']==a['budget_exact_vs_Code_B']==600
print('PASS: release integrity, 132 resampling results, H2 limits, and 1,200 new request/workload records independently verified.',flush=True)
if not args.extended_only:
 print('PASS: historical evidence and all nine archived numerical CSVs independently verified.',flush=True)
