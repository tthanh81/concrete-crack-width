"""Supplement the single point-budget case without modifying the parent LC run.
Same geometry, algorithm, epsilon and eta; only computation limits increase.
"""
from pathlib import Path
from collections import Counter
from importlib.metadata import version
import argparse,csv,hashlib,json,sys,time
sys.path.insert(0,str(Path(__file__).parent))
import run_local_lc as base

ROOT=base.ROOT
PARENT=ROOT/"outputs/width_lc_full_v1"
OUT=ROOT/"outputs/width_lc_final_v1"
EXTRA_BUDGETS=[dict(max_calls=1025,point_max_splits=4000000),
               dict(max_calls=1025,point_max_splits=16000000)]

def final_index(path,items):
    fields=["No","Profile","result_json","run_config_sha256","geometry_npz","geometry_sha256"]
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for item in items:writer.writerow({k:item[k] for k in fields})
    temp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((PARENT/"run_config.json").read_text(encoding="utf-8"))
    cfg_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    base.require(cfg_hash==json.loads((PARENT/"summary.json").read_text())["run_config_sha256"],"Unexpected parent LC configuration")
    for path,digest in cfg["code_sha256"].items():
        base.require(base.sha(path)==digest,"Original LC source changed: "+path)
    for name,v in cfg["versions"].items():
        base.require(version(name)==v,"Original width environment changed: "+name)
    base.require(base.sha(base.GEO/"geometry.csv")==cfg["geometry_csv_sha256"],"Geometry table changed")
    with (PARENT/"results.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    base.require(len(rows)==16010,"Incomplete parent width table")
    failed=[r for r in rows if r["status"]!="converged"]
    base.require(len(failed)==1 and failed[0]["status"]=="point_budget",
                 "Expected exactly one point_budget record; inspect new statuses first")
    row=failed[0]
    base.require(row["Profile"]=="CMd_0.28_2mths_Image6_Gridline2370-4000_Stage4",
                 "Unresolved identity changed")
    original=json.loads(Path(row["result_json"]).read_text(encoding="utf-8"))
    base.require(original["run_config_sha256"]==cfg_hash,"Parent record configuration mismatch")
    S,a,b,constants,geometry_hash,file_hash=base.load_geometry(row)
    base.require(file_hash==original["geometry_file_sha256"],"Geometry file changed")
    extension_cfg=dict(schema="single_LC_budget_extension_v1",parent_run_config_sha256=cfg_hash,
        parent_results_sha256=base.sha(PARENT/"results.csv"),
        original_failed_result_sha256=base.sha(row["result_json"]),
        Profile=row["Profile"],geometry_sha256=geometry_hash,geometry_file_sha256=file_hash,
        epsilon_pixels=base.EPSILON,eta_pixels=base.ETA,configuration="LC",
        point_backend="numba",point_partition="angle",t0=.5,extra_budgets=EXTRA_BUDGETS,
        parent_algorithm_code_sha256=cfg["code_sha256"],extension_code_sha256=base.sha(__file__),
        versions=cfg["versions"],
        purpose="Supplement computation budget; no change to geometry or tolerance")
    extension_hash=hashlib.sha256(json.dumps(extension_cfg,sort_keys=True).encode()).hexdigest()
    if OUT.exists():
        base.require((OUT/"run_config.json").exists() and
            json.loads((OUT/"run_config.json").read_text(encoding="utf-8"))==extension_cfg,
            "Existing supplement has a different configuration; preserve it and use a new version")
    else:
        OUT.mkdir(parents=True,exist_ok=False)
        base.atomic_json(OUT/"run_config.json",extension_cfg)
    folder=OUT/"records";folder.mkdir(exist_ok=True)
    target=folder/(row["Profile"]+".json")
    print("PLAN PASS: 16009 converged parent results preserved; one budget extension",flush=True)
    print("PROFILE:",row["Profile"],flush=True)
    print("SAME epsilon/eta:",base.EPSILON,base.ETA,"pixels",flush=True)
    print("NEW split limits:",[x["point_max_splits"] for x in EXTRA_BUDGETS],flush=True)
    if args.check_only:
        print("GEOMETRY HASH:",geometry_hash,flush=True)
        print("CHECK COMPLETE. Supplementary solve has NOT started.",flush=True)
        return

    started=time.perf_counter()
    if target.exists():
        item=json.loads(target.read_text(encoding="utf-8"))
        base.require(item["run_config_sha256"]==extension_hash and
                     item["geometry_file_sha256"]==file_hash,
                     "Supplement identity/config mismatch")
        base.require(item["status"]=="converged","Stored supplement remains unresolved; inspect it")
        base.validate_solution(item["attempt_results"][-1]["result"])
        print("RESUME: supplementary converged result already saved",flush=True)
    else:
        warm=base.ConvexPolygon([[0,0],[10,0],[10,4],[0,4]])
        warm_result=base.point_width(warm,[5,2],base.ETA,partition="angle",backend="numba",trace=False)
        base.require(warm_result["status"]=="converged","Compiled backend warmup failed")
        item=dict(original)
        item["attempt_results"]=[dict(x,origin_run_config_sha256=cfg_hash)
                                  for x in original["attempt_results"]]
        item.update(run_config_sha256=extension_hash,parent_run_config_sha256=cfg_hash,
                    parent_result_json=row["result_json"],result_json=str(target))
        offset=len(item["attempt_results"])
        for number,budget in enumerate(EXTRA_BUDGETS,offset+1):
            print("SUPPLEMENT ATTEMPT",number,"|",budget,flush=True)
            tick=time.perf_counter()
            result=base.algorithm2(S,a,b,epsilon=base.EPSILON,eta=base.ETA,
                Lf=constants["Lf"],B=constants["B"],concavity=True,t0=.5,
                partition="angle",point_backend="numba",trace=False,**budget)
            elapsed=time.perf_counter()-tick
            item["attempt_results"].append(dict(attempt=number,budget=budget,
                elapsed_seconds=elapsed,result=result,origin_run_config_sha256=extension_hash))
            item["status"]=result["status"]
            base.atomic_json(target,item)
            base.validate_solution(result)
            print("RESULT:",result["status"],"| outer gap:",result["gap"],
                  "| point calls:",result["n_calls"],"| seconds:",round(elapsed,3),flush=True)
            if result["status"] not in base.RETRY_STATUSES:break
        base.require(item["status"]=="converged",
                     "Supplement remains unresolved; retain outputs and inspect before analysis")

    # Validate every referenced result; only one numerical solve is supplemented.
    allitems=[]
    for n,r in enumerate(rows,1):
        if r["Profile"]==row["Profile"]:
            current=item;expected_hash=extension_hash
        else:
            current=json.loads(Path(r["result_json"]).read_text(encoding="utf-8"))
            expected_hash=cfg_hash
        base.require(current["Profile"]==r["Profile"] and
                     current["run_config_sha256"]==expected_hash,
                     "Result identity/config mismatch")
        base.require(current["geometry_file_sha256"]==base.sha(current["geometry_npz"]),
                     "Referenced input geometry changed")
        base.require(current["status"]=="converged","Unresolved case in final dataset")
        base.validate_solution(current["attempt_results"][-1]["result"])
        allitems.append(current)
        if n%2000==0 or n==16010:
            print("FINAL VALID",n,"/16010",flush=True)
    base.require(len({d["Profile"] for d in allitems})==16010,"Duplicate Profile")
    base.export_csv(OUT/"results.csv",allitems)
    final_index(OUT/"record_sources.csv",allitems)
    summary=dict(expected_valid_geometries=16010,processed=len(allitems),
        converged=16010,unresolved=0,parent_converged_preserved=16009,supplemented_records=1,
        extra_attempts=len(item["attempt_results"])-len(original["attempt_results"]),
        epsilon_pixels=base.EPSILON,eta_pixels=base.ETA,pixel_size_um=base.SCALE,
        geometry_statuses=cfg["geometry_statuses"],
        supplemented_profile=row["Profile"],supplemented_width_um=item["attempt_results"][-1]["result"]["width_mid"]*base.SCALE,
        parent_run_config_sha256=cfg_hash,extension_run_config_sha256=extension_hash,
        seconds_this_attempt=time.perf_counter()-started,output=str(OUT),
        results_csv=str(OUT/"results.csv"),record_sources_csv=str(OUT/"record_sources.csv"),
        RQ1_paired_timing_started=False)
    base.atomic_json(OUT/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("FINAL LC DATASET COMPLETE: 16010 converged; parent files unchanged.",flush=True)

if __name__=="__main__":main()
