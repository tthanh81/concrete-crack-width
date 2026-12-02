"""Check regenerated tables against the current report and key cohort counts."""
from pathlib import Path
import re,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def normalized(s):return re.sub(r'\s+','',s)
def main():
 checked=[]
 for ref in sorted((ROOT/'docs/table_reference').glob('*.tex')):
  generated=ROOT/'Sections/generated'/ref.name
  assert normalized(ref.read_text(encoding='utf-8'))==normalized(generated.read_text(encoding='utf-8')),ref.name
  checked.append(ref.name)
 assert len(checked)==9
 a=json.loads((ROOT/'results/analysis/analysis_audit.json').read_text())
 assert (a['input_records'],a['valid_geometry'],a['converged'],a['complete_positions'],a['positive_baseline_positions'])==(19098,15895,15895,2070,1984)
 r=pd.read_csv(ROOT/'results/analysis/rq2_summary.csv');v=r[r.group=='ALL'].iloc[0]
 assert round(v.mean_d,2)==58.82 and round(v.mean_numeric_half_gap,3)==.393
 result=dict(tables_equal_current_report=checked,cohorts=True,mean_signed_difference=float(v.mean_d),mean_numeric_half_gap=float(v.mean_numeric_half_gap),passed=True)
 (ROOT/'results/verification/repository_checks.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
