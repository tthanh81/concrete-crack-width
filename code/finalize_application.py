"""Merge the declared retry, preserving both attempts and provenance."""
from pathlib import Path
import json,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
 def read(folder):return [json.loads(l) for l in (ROOT/'results'/folder/'results.jsonl').read_text(encoding='utf-8').splitlines()]
 first=read('application_numba');retry=read('application_retry');lookup={r['record_id']:r for r in first}
 declared=set(json.loads((ROOT/'results/retry_ids.json').read_text()))
 assert set(r['record_id'] for r in retry)==declared
 for r in retry:
  old=lookup[r['record_id']]
  assert old['status'] in ['budget','point_budget'] and r['geometry_sha256']==old['geometry_sha256']
  assert r['epsilon']==old['epsilon'] and r['eta']==old['eta']
  r.update(attempt='retry',initial_status=old['status']);lookup[r['record_id']]=r
 final=[]
 for idx,r in sorted(lookup.items()):
  if 'attempt' not in r:r.update(attempt='initial',initial_status=r['status'])
  final.append(r)
 g=pd.read_csv(ROOT/'results/geometry/geometry.csv');assert set(lookup)==set(g[g.status=='valid'].record_id)
 out=ROOT/'results/application_final';out.mkdir(exist_ok=True)
 (out/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in final),encoding='utf-8')
 pd.DataFrame(final).to_csv(out/'results.csv',index=False,encoding='utf-8-sig')
 manifest=dict(n=len(final),retry=len(retry),statuses=pd.Series([r['status'] for r in final]).value_counts().to_dict(),
  sources={f:hashlib.sha256((ROOT/'results'/f/'results.jsonl').read_bytes()).hexdigest() for f in ['application_numba','application_retry']})
 (out/'merge_audit.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
