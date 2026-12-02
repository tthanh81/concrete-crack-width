"""Read primitive training metadata from pickle opcodes without executing pickle."""
from pathlib import Path
import zipfile,pickletools,json,hashlib,argparse
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def primitive_field(ops,field):
 memo={}
 for i,(op,arg,pos) in enumerate(ops[:-1]):
  nxt,narg,_=ops[i+1]
  if op.name in ('BINUNICODE','SHORT_BINUNICODE') and nxt.name in ('BINPUT','LONG_BINPUT'):
   memo[narg]=arg
 start=next(i for i,(op,arg,pos) in enumerate(ops) if arg==field)
 i=start+1
 while ops[i][0].name!='EMPTY_DICT':i+=1
 stack=[];MARK=object()
 for op,arg,pos in ops[i:]:
  name=op.name
  if name=='EMPTY_DICT':stack.append({})
  elif name=='EMPTY_LIST':stack.append([])
  elif name=='MARK':stack.append(MARK)
  elif name in ('BINUNICODE','SHORT_BINUNICODE','BINFLOAT','BININT','BININT1','BININT2','LONG1'):stack.append(arg)
  elif name in ('BINPUT','LONG_BINPUT'):memo[arg]=stack[-1]
  elif name in ('BINGET','LONG_BINGET'):stack.append(memo[arg])
  elif name in ('NEWTRUE','NEWFALSE'):stack.append(name=='NEWTRUE')
  elif name=='NONE':stack.append(None)
  elif name in ('APPENDS','SETITEMS'):
   j=max(k for k,v in enumerate(stack) if v is MARK);values=stack[j+1:];del stack[j:]
   if name=='APPENDS':stack[-1].extend(values)
   else:
    stack[-1].update(zip(values[::2],values[1::2]))
    if len(stack)==1:return stack[0]
  else:raise ValueError(f'Nonprimitive opcode {name} in {field}')
 raise ValueError('Unfinished primitive dict')

def main():
 p=argparse.ArgumentParser();p.add_argument('--training',type=Path,required=True);a=p.parse_args()
 out=ROOT/'results/training_audit';out.mkdir(exist_ok=True);results=[]
 for f in a.training.rglob('best.pt'):
  z=zipfile.ZipFile(f);ops=list(pickletools.genops(z.read(next(n for n in z.namelist() if n.endswith('data.pkl')))))
  history=primitive_field(ops,'train_results');metrics=primitive_field(ops,'train_metrics')
  d=pd.DataFrame(history);d.to_csv(out/(f.parent.parent.name+'_embedded_results.csv'),index=False)
  results.append(dict(model=f.parent.parent.name,weights_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
     rows=len(d),last_epoch=int(d.epoch.iloc[-1]),stored_metrics=metrics))
  if 'finetuned' in f.parent.parent.name:
   csv=pd.read_csv(f.parent.parent/'results.csv')
   assert list(d.columns)==list(csv.columns)
   assert np.allclose(d.to_numpy(),csv.to_numpy(),atol=1e-8,rtol=0)
   results[-1]['embedded_matches_supplied_csv']=True
 (out/'training_metadata_audit.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 print(json.dumps(results,indent=2))

if __name__=='__main__':main()
