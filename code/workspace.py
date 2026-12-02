"""Materialize lossless inputs into an isolated workspace, or run a script there."""
from pathlib import Path
import argparse,hashlib,json,gzip,shutil,subprocess,sys,os
REPO=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='action',required=True)
 i=sp.add_parser('init');i.add_argument('directory',type=Path)
 e=sp.add_parser('exec');e.add_argument('directory',type=Path);e.add_argument('script');e.add_argument('args',nargs=argparse.REMAINDER)
 a=p.parse_args();dest=a.directory.resolve()
 if a.action=='exec':
  if not (dest/'.crack-workspace.json').exists():p.error('Initialize this workspace first')
  script=dest/'code'/a.script
  if script.parent!=dest/'code' or not script.is_file():p.error('Choose a script filename in code/')
  env=dict(os.environ,PYTHONIOENCODING='utf-8')
  raise SystemExit(subprocess.call([sys.executable,str(script),*a.args],cwd=dest,env=env))
 if dest==REPO or REPO in dest.parents and dest.relative_to(REPO).parts[0] not in ('outputs',):
  p.error('Use a new outputs/... directory or a directory outside the repository')
 if dest.exists():p.error('Destination exists; choose a new directory to preserve earlier results')
 manifest=json.loads((REPO/'docs/source_manifest.json').read_text(encoding='utf-8'))
 # Verify all input bytes before creating the workspace.
 for entry in manifest['files']:
  for s in entry['stored']:
   if sha(REPO/s['path'])!=s['sha256']:raise ValueError('Hash mismatch: '+s['path'])
 dest.mkdir(parents=True)
 for entry in manifest['files']:
  q=dest/entry['target'];q.parent.mkdir(parents=True,exist_ok=True)
  if entry['encoding']=='parts':
   with q.open('wb') as f:
    for s in entry['stored']:
     with (REPO/s['path']).open('rb') as src:shutil.copyfileobj(src,f)
  elif entry['encoding'] in ('gzip','gzip_parts'):
   packed=b''.join((REPO/s['path']).read_bytes() for s in entry['stored'])
   q.write_bytes(gzip.decompress(packed))
  else:shutil.copy2(REPO/entry['stored'][0]['path'],q)
  if not entry['edited'] and sha(q)!=entry['source_sha256']:raise ValueError('Restored input mismatch: '+str(q))
 shutil.copytree(REPO/'docs/table_reference',dest/'docs/table_reference')
 # Figures are delivered under figures/, while original generators retain Images/.
 (dest/'Images/revision').mkdir(parents=True,exist_ok=True)
 (dest/'Sections/generated').mkdir(parents=True,exist_ok=True)
 for n in ['workspace.py','check_repository.py']:
  if (REPO/'code'/n).exists():shutil.copy2(REPO/'code'/n,dest/'code'/n)
 (dest/'.crack-workspace.json').write_text(json.dumps(dict(source=str(REPO),report_sha256=manifest['report_sha256']),indent=2))
 print('Initialized',dest,'with byte-exact original inputs (edited presentation code listed in manifest)')
if __name__=='__main__':main()
