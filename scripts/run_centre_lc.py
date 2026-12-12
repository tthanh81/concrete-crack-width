"""Alg2-LC application to the freshly prepared local geometry.
--smoke validates a small saved-output/resume run; --run processes all eligible
geometries. RQ1 paired timing experiments are a separate later stage.
"""
from pathlib import Path
from collections import Counter
from importlib.metadata import version
from datetime import datetime,timezone
import argparse,csv,hashlib,json,math,os,platform,sys,time,traceback
import numpy as np
sys.path.insert(0,str(Path(__file__).with_name("width_lib")))
from width_algorithms import ConvexPolygon,algorithm2,point_width

ROOT=Path(__file__).resolve().parents[1]
GEO=ROOT/"outputs/geometry_centre_v2"
VERIFY=ROOT/"outputs/width_verification_v1/verification.json"
EPSILON=.25
ETA=.1
SCALE=3.96875
BUDGETS=[dict(max_calls=257,point_max_splits=200000),
         dict(max_calls=1025,point_max_splits=1000000)]
RETRY_STATUSES={"budget","point_budget"}

def require(ok,message):
    if not ok:raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def convert(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)

def atomic_json(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    with temp.open("w",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,default=convert,allow_nan=False)
    os.replace(temp,path)

def geometry_hash(vertices,a,b):
    h=hashlib.sha256()
    for value in [vertices,a,b]:
        value=np.asarray(value,dtype=np.float64)
        h.update(str(value.shape).encode());h.update(value.tobytes())
    return h.hexdigest()

def load_geometry(row):
    file=Path(row["geometry_npz"])
    with np.load(file,allow_pickle=False) as z:
        require(str(z["Profile"].item())==row["Profile"],"Geometry identity mismatch")
        info=json.loads(str(z["info_json"].item()))
        require(info["status"]=="valid" and not info["needs_geometry_review"],
                "Geometry is not eligible for automatic width solving")
        vertices=np.array(z["S"],dtype=np.float64)
        a=np.array(z["a"],dtype=np.float64);b=np.array(z["b"],dtype=np.float64)
        digest=geometry_hash(vertices,a,b)
        require(digest==info["geometry_sha256"]==row["geometry_sha256"],"S/G hash mismatch")
        model=ConvexPolygon(vertices)
        constants=model.segment_data(a,b)
        require(constants["r_G"]>1e-7,"Insufficient G clearance")
        for key in ["Lf","B","r_G"]:
            require(np.isclose(constants[key],info[key],rtol=1e-12,atol=1e-8),
                    "Geometry constant mismatch: "+key)
        return model,a,b,constants,digest,sha(file)

def validate_solution(result):
    for key in ["L","U","gap","width_mid","t_best","ell_best","u_best"]:
        require(math.isfinite(float(result[key])),"Nonfinite solver output: "+key)
    require(result["L"]<=result["U"]+1e-8,"Invalid final bounds")
    require(np.isclose(result["width_mid"],(result["L"]+result["U"])/2,
                       rtol=1e-12,atol=1e-9),"Incorrect bound midpoint")
    if result["status"]=="converged":
        require(result["gap"]<=EPSILON+1e-8,"Outer gap exceeds tolerance")
        for point in result["points"].values():
            require(point["status"]=="converged","Unfinished inner solve")
            require(point["ell"]<=point["u"]+1e-8,"Invalid point bounds")
            require(point["gap"]<=ETA+1e-8,"Inner gap exceeds tolerance")

def export_csv(path,artifacts):
    fields=["No","Profile","Series","Image_CSV","Image_TIFF","Gridline","Stage","day",
            "status","attempts","L_pixels","U_pixels","gap_pixels","width_um",
            "L_um","U_um","numeric_half_gap_um","t_best","p_best_x","p_best_y",
            "n_calls","chord_calls","point_splits","seconds_final_attempt",
            "seconds_all_attempts","geometry_sha256","geometry_npz","result_json","reason"]
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for item in artifacts:
            row={k:item.get(k,"") for k in fields}
            attempts=item.get("attempt_results",[])
            result=attempts[-1]["result"] if attempts else None
            row["attempts"]=len(attempts)
            row["status"]=item["status"]
            if result:
                row.update(L_pixels=result["L"],U_pixels=result["U"],gap_pixels=result["gap"],
                    t_best=result["t_best"],p_best_x=result["p_best"][0],p_best_y=result["p_best"][1],
                    n_calls=result["n_calls"],chord_calls=result["chord_calls"],
                    point_splits=result["point_splits"],seconds_final_attempt=result["seconds"],
                    seconds_all_attempts=sum(a["elapsed_seconds"] for a in attempts))
                # Failed attempts retain bounds in JSON, but no accepted physical-unit estimate.
                if item["status"]=="converged":
                    row.update(width_um=result["width_mid"]*SCALE,L_um=result["L"]*SCALE,
                               U_um=result["U"]*SCALE,numeric_half_gap_um=result["gap"]*SCALE/2)
            writer.writerow(row)
    os.replace(temp,path)

def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke",action="store_true")
    group.add_argument("--run",action="store_true")
    args=parser.parse_args()
    verification=json.loads(VERIFY.read_text(encoding="utf-8"))
    require(verification["status"]=="PASS","Numerical verification has not passed")
    require(sha(ROOT/"outputs/geometry_full_v1/geometry.csv")==verification["geometry_csv_sha256"],"Geometry table changed after verification")
    for path,digest in verification["code_sha256"].items():
        require(sha(path)==digest,"Verified width source changed: "+path)
    for name,v in verification["versions"].items():
        require(version(name)==v,"Verified environment changed: "+name)
    with (GEO/"geometry.csv").open(encoding="utf-8-sig",newline="") as f:
        allrows=list(csv.DictReader(f))
    statuses=Counter(r["status"] for r in allrows)
    require(len(allrows)==19098 and statuses["valid"]==16010,"Geometry cohort changed")
    require(not statuses["record_error"],"Unresolved geometry record errors")
    selected=[r for r in allrows if r["status"]=="valid"]
    require(len({r["Profile"] for r in selected})==len(selected),"Duplicate eligible Profile")
    require(args.run,"Use --run for revised LC")
    selected=[r for r in selected if r["selection_corrected"]=="True"]
    require(len(selected)==6,"Expected six changes")
    out=ROOT/"outputs/width_lc_six_v2"
    config=dict(schema="LC_six_v2",geometry_csv_sha256=sha(GEO/"geometry.csv"),
        geometry_config_sha256=json.loads((GEO/"summary.json").read_text())["geometry_config_sha256"],
        verification_sha256=sha(VERIFY),configuration="LC",epsilon_pixels=EPSILON,eta_pixels=ETA,
        pixel_size_um=SCALE,point_partition="angle",point_backend="numba",fastmath=False,t0=.5,
        attempt_budgets=BUDGETS,retry_statuses=sorted(RETRY_STATUSES),
        failed_width_policy="keep explicit status; no accepted width estimate",
        representative="midpoint of global bounds",expected_records=len(selected),
        complete_geometry_records=19098,eligible_geometry_records=16010,
        geometry_statuses=dict(statuses),versions=verification["versions"],
        python=platform.python_version(),
        code_sha256={str(p):sha(p) for p in [Path(__file__),*sorted(Path(__file__).with_name("width_lib").glob("*.py"))]},
        purpose="LC application; not the RQ1 paired timing experiment",uses_MANwidth=False)
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if out.exists():
        require((out/"run_config.json").exists() and
                json.loads((out/"run_config.json").read_text(encoding="utf-8"))==config,
                "Existing width run uses a different configuration; preserve it and use another version")
    else:
        out.mkdir(parents=True,exist_ok=False);atomic_json(out/"run_config.json",config)
    folder=out/"records";folder.mkdir(exist_ok=True)
    require(not ({p.stem for p in folder.glob("*.json")}-{r["Profile"] for r in selected}),
            "Unexpected result files in output")
    print("ELIGIBLE:",len(selected),"| epsilon:",EPSILON,"px | eta:",ETA,"px",flush=True)
    print("Warming compiled backend...",flush=True)
    warm=time.perf_counter()
    test=ConvexPolygon([[0,0],[10,0],[10,4],[0,4]])
    warm_result=point_width(test,[5,2],ETA,partition="angle",backend="numba",trace=False)
    require(warm_result["status"]=="converged","Backend warmup failed")
    warm_seconds=time.perf_counter()-warm
    print("Backend ready. Warmup excluded from solver timings.",flush=True)
    artifacts=[];counts=Counter();retry_count=0;resumed=0;start=time.perf_counter()
    with (out/"events.jsonl").open("a",encoding="utf-8",buffering=1) as log:
        def event(data):
            data["utc"]=datetime.now(timezone.utc).isoformat()
            log.write(json.dumps(data,ensure_ascii=False,default=convert,allow_nan=False)+"\n")
        for n,row in enumerate(selected,1):
            file=folder/(row["Profile"]+".json")
            if file.exists():
                item=json.loads(file.read_text(encoding="utf-8"))
                require(item["run_config_sha256"]==config_hash and item["Profile"]==row["Profile"],
                        "Saved width record identity/config mismatch")
                require(item["geometry_file_sha256"]==sha(row["geometry_npz"]),"Input geometry file changed")
                if item["status"]=="converged":
                    validate_solution(item["attempt_results"][-1]["result"])
                resumed+=1
            else:
                item=dict(No=int(row["No"]),Profile=row["Profile"],Series=row["Series"],
                    Image_CSV=int(row["Image_CSV"]),Image_TIFF=int(row["Image_TIFF"]),
                    Gridline=row["Gridline"],Stage=int(row["Stage"]),day=int(row["day"]),
                    geometry_npz=row["geometry_npz"],geometry_sha256=row["geometry_sha256"],
                    geometry_file_sha256=sha(row["geometry_npz"]),run_config_sha256=config_hash,
                    result_json=str(file),attempt_results=[])
                try:
                    S,a,b,constants,digest,file_hash=load_geometry(row)
                    item["geometry_constants"]=constants
                    for attempt,budget in enumerate(BUDGETS,1):
                        tick=time.perf_counter()
                        result=algorithm2(S,a,b,epsilon=EPSILON,eta=ETA,Lf=constants["Lf"],
                            B=constants["B"],concavity=True,t0=.5,partition="angle",
                            point_backend="numba",trace=False,**budget)
                        elapsed=time.perf_counter()-tick
                        validate_solution(result)
                        require(np.allclose(result["p_best"],a+result["t_best"]*(b-a),
                                            rtol=1e-12,atol=1e-8),"Best point is not on the fixed G")
                        item["attempt_results"].append(dict(attempt=attempt,budget=budget,
                                                           elapsed_seconds=elapsed,result=result))
                        event(dict(Profile=row["Profile"],attempt=attempt,status=result["status"],
                                   n_calls=result["n_calls"],gap_pixels=result["gap"],
                                   elapsed_seconds=elapsed))
                        if result["status"] not in RETRY_STATUSES or attempt==len(BUDGETS):break
                        print("RETRY:",row["Profile"],"| status:",result["status"],flush=True)
                    item["status"]=item["attempt_results"][-1]["result"]["status"]
                except Exception as exc:
                    item.update(status="error",reason=repr(exc),traceback=traceback.format_exc())
                    event(dict(Profile=row["Profile"],status="error",reason=repr(exc)))
                    print("WIDTH ERROR:",row["Profile"],repr(exc),flush=True)
                atomic_json(file,item)
            if len(item.get("attempt_results",[]))>1:retry_count+=1
            counts[item["status"]]+=1;artifacts.append(item)
            if n%25==0 or n==len(selected):
                print(f"LC {n}/{len(selected)} | converged={counts['converged']} "
                      f"| unresolved={n-counts['converged']} | retried={retry_count} "
                      f"| elapsed_min={(time.perf_counter()-start)/60:.1f}",flush=True)
            if n%100==0 or n==len(selected):export_csv(out/"results.csv",artifacts)
    summary=dict(expected_valid_geometries=len(selected),processed=len(artifacts),
        converged=counts["converged"],unresolved=len(selected)-counts["converged"],
        statuses=dict(counts),retried_records=retry_count,resumed_records=resumed,
        epsilon_pixels=EPSILON,eta_pixels=ETA,pixel_size_um=SCALE,
        geometry_statuses=dict(statuses),warmup_seconds=warm_seconds,
        seconds_this_attempt=time.perf_counter()-start,run_config_sha256=config_hash,
        output=str(out),RQ1_paired_timing_started=False)
    atomic_json(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    require(summary["unresolved"]==0,"Unresolved width records remain; inspect saved statuses before analysis")
    parent=ROOT/"outputs/width_lc_final_v1"
    final=ROOT/"outputs/width_lc_centre_v2"
    def read(p):
        with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
    def save(name,rows):
        tmp=final/(name+".tmp")
        with tmp.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(final/name)
    def index(rows):return {r["Profile"]:r for r in rows}
    geo=index([r for r in allrows if r["status"]=="valid"])
    old=index(read(parent/"results.csv"))
    src=index(read(parent/"record_sources.csv"))
    new=index(read(out/"results.csv"))
    require(len(old)==16010 and old.keys()==geo.keys()==src.keys(),"Incomplete parent")
    require({p for p in old if old[p]["geometry_sha256"]!=geo[p]["geometry_sha256"]}==set(new),"Changed geometry set differs")
    pairs=read(ROOT/"outputs/rq1_pairs_v1/pairs.csv")
    require(len(pairs)==72 and not set(new).intersection(index(pairs)),"RQ1 overlap")
    changes=[]
    for p,r in new.items():
        changes.append(dict(Profile=p,old_um=old[p]["width_um"],new_um=r["width_um"],gap_px=r["gap_pixels"]))
        print(changes[-1],flush=True)
        old[p]=r
        src[p]={k:config_hash if k=="run_config_sha256" else r[k] for k in src[p]}
    for p,r in old.items():
        require(r["status"]=="converged" and 0<=float(r["gap_pixels"])<=EPSILON+1e-8,"Invalid gap")
        require(all(r[k]==geo[p][k] for k in ["No","geometry_npz","geometry_sha256"]),"Geometry mismatch")
        require(all(r[k]==src[p][k] for k in ["No","geometry_npz","geometry_sha256","result_json"]),"Source mismatch")
    final.mkdir(exist_ok=True)
    save("results.csv",list(old.values()))
    save("record_sources.csv",list(src.values()))
    save("changes.csv",changes)
    atomic_json(final/"summary.json",dict(status="PASS",converged=len(old),preserved=16004,revised=6,
        parent_sha256=sha(parent/"results.csv"),six_config=config_hash,rq1_overlap=0,uses_MANwidth=False))
    print("MERGED PASS: 16004 preserved, 6 revised, no RQ1 overlap")

if __name__=="__main__":main()