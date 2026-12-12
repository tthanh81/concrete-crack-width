"""Fixed 72-case RQ1 comparison using fresh local geometry.
One serial warmed timing pass, alternating L/LC order; work counts are primary.
LC application timings from the previous full run are not read or reused.
"""
from pathlib import Path
from collections import defaultdict,Counter
from importlib.metadata import version
from datetime import datetime,timezone
from statistics import median
import argparse,csv,hashlib,json,math,os,platform,sys,time,uuid
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import run_local_lc as base

ROOT=base.ROOT
SELECT=ROOT/"outputs/rq1_selection_v1"
POINT_SPLITS=4000000

def freeze_selection():
    with (base.GEO/"geometry.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    verify=json.loads(base.VERIFY.read_text(encoding="utf-8"))
    base.require(verify["status"]=="PASS","Width verification has not passed")
    geometry_sha=base.sha(base.GEO/"geometry.csv")
    base.require(geometry_sha==verify["geometry_csv_sha256"],"Geometry table changed")
    groups=defaultdict(list)
    for row in rows:
        if row["status"]=="valid" and int(row["Image_CSV"])==1:
            groups[(row["Series"],int(row["Stage"]))].append(row)
    base.require(len(groups)==24,"Need four Series x six Stage groups")
    selection=[]
    for (series,stage),group in sorted(groups.items()):
        group=sorted(group,key=lambda r:(float(r["B"]),int(r["No"])))
        base.require(len(group)>=3,"Too few eligible geometries in a stratum")
        for quantile in [.2,.5,.8]:
            rank=round(quantile*(len(group)-1))
            row=dict(group[rank])
            row.update(pair_id=len(selection)+1,quantile=quantile,
                       rank_zero_based=rank,stratum_eligible=len(group),
                       geometry_file_sha256=base.sha(row["geometry_npz"]))
            selection.append(row)
    base.require(len(selection)==72 and len({r["Profile"] for r in selection})==72,
                 "Selection contains duplicate or missing records")
    base.require(set(Counter(r["Series"] for r in selection).values())=={18},
                 "Series allocation is not 18 cases each")
    spec=dict(source_geometry_csv_sha256=geometry_sha,selected_records=72,
        rule="CSV Image1 within each Series and Stage; sort by B then original CSV No; round(q*(n-1)) for q=.2,.5,.8",
        uses_width_results_or_performance=False,random_sample=False,
        scope="Four image groups and six stages; not a population-representative sample",
        records=selection)
    SELECT.mkdir(parents=True,exist_ok=True)
    path=SELECT/"selection.json"
    if path.exists():
        base.require(json.loads(path.read_text(encoding="utf-8"))==spec,"Frozen RQ1 selection changed")
    else:
        base.atomic_json(path,spec)
        fields=list(selection[0])
        with (SELECT/"selection.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(selection)
    return selection,verify,path

def validate_pair(pair):
    L=pair["runs"]["L"]["result"];LC=pair["runs"]["LC"]["result"]
    for r in [L,LC]:
        base.require(r["status"]=="converged","RQ1 pair did not reach the common tolerance")
        base.validate_solution(r)
    base.require(max(L["L"],LC["L"])<=min(L["U"],LC["U"])+1e-7,
                 "Paired result intervals do not overlap")
    base.require(L["epsilon"]==LC["epsilon"]==base.EPSILON and L["eta"]==LC["eta"]==base.ETA,
                 "Paired tolerances differ")

def table(path,pairs):
    fields=["pair_id","Profile","Series","Image_CSV","Image_TIFF","Gridline","Stage",
            "quantile","order","geometry_sha256",
            "calls_L","calls_LC","chords_L","chords_LC","seconds_L","seconds_LC",
            "gap_L_pixels","gap_LC_pixels","call_ratio_LC_L","chord_ratio_LC_L",
            "time_ratio_LC_L","pair_json","session_id"]
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for p in pairs:
            left=p["runs"]["L"]["result"];right=p["runs"]["LC"]["result"]
            row={k:p.get(k,"") for k in fields}
            row["order"]="-".join(p["order"])
            row.update(calls_L=left["n_calls"],calls_LC=right["n_calls"],
                chords_L=left["chord_calls"],chords_LC=right["chord_calls"],
                seconds_L=left["seconds"],seconds_LC=right["seconds"],
                gap_L_pixels=left["gap"],gap_LC_pixels=right["gap"],
                call_ratio_LC_L=right["n_calls"]/left["n_calls"],
                chord_ratio_LC_L=right["chord_calls"]/left["chord_calls"],
                time_ratio_LC_L=right["seconds"]/left["seconds"])
            writer.writerow(row)
    os.replace(temp,path)

def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    selection,verification,selection_path=freeze_selection()
    print("SELECTION FROZEN: 72 distinct cases; 18 per Series; 3 per Series/Stage",flush=True)
    print("Selection uses geometry only; CSV Image1 in each Series.",flush=True)
    for path,digest in verification["code_sha256"].items():
        base.require(base.sha(path)==digest,"Verified width source changed")
    for name,v in verification["versions"].items():
        base.require(version(name)==v,"Verified width environment changed")
    final_summary=json.loads((ROOT/"outputs/width_lc_final_v1/summary.json").read_text())
    base.require(final_summary["converged"]==16010 and final_summary["unresolved"]==0,
                 "Full LC dataset has not finished")
    for row in selection:
        S,a,b,constants,digest,file_hash=base.load_geometry(row)
        base.require(file_hash==row["geometry_file_sha256"],"Selected geometry changed")
    if args.prepare:
        print("PREPARATION PASS. No RQ1 timing runs started.",flush=True)
        print("OUTPUT:",SELECT,flush=True)
        return
    rows=[selection[0],selection[37]] if args.smoke else selection
    output=ROOT/"outputs"/("rq1_smoke_v1" if args.smoke else "rq1_pairs_v1")
    config=dict(schema="local_RQ1_pairs_v1",selection_sha256=base.sha(selection_path),
        verification_sha256=base.sha(base.VERIFY),expected_pairs=len(rows),
        selected_pair_ids=[r["pair_id"] for r in rows],epsilon_pixels=base.EPSILON,
        eta_pixels=base.ETA,point_backend="numba",point_max_splits=POINT_SPLITS,
        outer_call_cap="unbounded",t0=.5,partition="angle",fastmath=False,
        order_rule="L first for odd pair_id; LC first for even pair_id",
        repetitions=1,serial=True,work_counts_primary=True,
        timing_scope="One warmed pass on this computer; no timing confidence intervals",
        incomplete_pair_policy="preserve failed/partial event; rerun both configurations together on resume",
        uses_previous_LC_application_timings=False,
        code_sha256={str(p):base.sha(p) for p in [Path(__file__),*sorted(Path(__file__).with_name("width_lib").glob("*.py"))]},
        versions=verification["versions"],python=platform.python_version(),
        machine=platform.machine(),processor=platform.processor(),logical_cpus=os.cpu_count())
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if output.exists():
        base.require((output/"config.json").exists() and
                json.loads((output/"config.json").read_text(encoding="utf-8"))==config,
                "RQ1 configuration changed; preserve this version and use a new output")
    else:
        output.mkdir(parents=True,exist_ok=False);base.atomic_json(output/"config.json",config)
    folder=output/"pairs";folder.mkdir(exist_ok=True)
    require_known={f'{int(r["pair_id"]):03d}.json' for r in rows}
    base.require(not ({p.name for p in folder.glob("*.json")}-require_known),"Unexpected saved pair files")
    print("Warmup: compiled point solver and both outer configurations...",flush=True)
    warm=base.ConvexPolygon([[0,0],[10,0],[10,4],[0,4]])
    for concavity in [False,True]:
        constants=warm.segment_data(np.array([2,2]),np.array([8,2]))
        answer=base.algorithm2(warm,[2,2],[8,2],epsilon=base.EPSILON,eta=base.ETA,
            Lf=constants["Lf"],B=constants["B"],concavity=concavity,
            point_backend="numba",partition="angle",point_max_splits=POINT_SPLITS,
            max_calls=float("inf"),trace=False)
        base.require(answer["status"]=="converged","RQ1 warmup did not converge")
    print("Warmup complete. Only the concavity flag changes within a pair.",flush=True)
    session_id=str(uuid.uuid4());pairs=[];start=time.perf_counter();resumed=0;failed=0
    with (output/"events.jsonl").open("a",encoding="utf-8",buffering=1) as log:
        def event(data):
            data["utc"]=datetime.now(timezone.utc).isoformat()
            data["session_id"]=session_id
            log.write(json.dumps(data,default=base.convert,allow_nan=False)+"\n")
        for n,row in enumerate(rows,1):
            pair_id=int(row["pair_id"]);path=folder/f"{pair_id:03d}.json"
            if path.exists():
                pair=json.loads(path.read_text(encoding="utf-8"))
                base.require(pair["config_sha256"]==config_hash and pair["Profile"]==row["Profile"],
                             "Saved pair identity/config mismatch")
                base.require(base.sha(row["geometry_npz"])==pair["geometry_file_sha256"],
                             "Saved pair geometry changed")
                validate_pair(pair);resumed+=1;pairs.append(pair)
            else:
                S,a,b,constants,digest,file_hash=base.load_geometry(row)
                order=["L","LC"] if pair_id%2 else ["LC","L"]
                pair=dict(pair_id=pair_id,Profile=row["Profile"],Series=row["Series"],
                    Image_CSV=int(row["Image_CSV"]),Image_TIFF=int(row["Image_TIFF"]),
                    Gridline=row["Gridline"],Stage=int(row["Stage"]),quantile=row["quantile"],
                    geometry_sha256=digest,geometry_file_sha256=file_hash,
                    geometry_constants=constants,config_sha256=config_hash,
                    order=order,runs={},session_id=session_id,pair_json=str(path))
                for label in order:
                    print(f"PAIR {pair_id}/72 | {label} START | {row['Profile']}",flush=True)
                    tick=time.perf_counter()
                    result=base.algorithm2(S,a,b,epsilon=base.EPSILON,eta=base.ETA,
                        Lf=constants["Lf"],B=constants["B"],concavity=label=="LC",t0=.5,
                        max_calls=float("inf"),point_max_splits=POINT_SPLITS,
                        partition="angle",point_backend="numba",trace=False)
                    wall=time.perf_counter()-tick
                    pair["runs"][label]=dict(result=result,wall_seconds=wall)
                    event(dict(pair_id=pair_id,Profile=row["Profile"],configuration=label,
                               status=result["status"],n_calls=result["n_calls"],
                               chord_calls=result["chord_calls"],seconds=result["seconds"],wall_seconds=wall))
                    print(f"{label} {result['status']} | calls={result['n_calls']} "
                          f"| chords={result['chord_calls']} | gap={result['gap']:.6f} "
                          f"| seconds={result['seconds']:.3f}",flush=True)
                base.require(base.geometry_hash(S.vertices,a,b)==digest,"S/G mutated during paired solve")
                try:validate_pair(pair)
                except Exception as exc:
                    failed+=1
                    base.atomic_json(output/f"failed_pair_{pair_id:03d}_{session_id}.json",
                                     dict(pair,error=repr(exc)))
                    print("PAIR UNRESOLVED:",pair_id,repr(exc),flush=True)
                    continue
                base.atomic_json(path,pair);pairs.append(pair)
            table(output/"pairs.csv",pairs)
            print(f"PAIRS COMPLETE {len(pairs)}/{len(rows)} | elapsed_min={(time.perf_counter()-start)/60:.1f}",flush=True)
    left=[p["runs"]["L"]["result"] for p in pairs]
    right=[p["runs"]["LC"]["result"] for p in pairs]
    summary=dict(expected_pairs=len(rows),completed_pairs=len(pairs),
        unresolved_pairs=len(rows)-len(pairs),failed_pairs_this_attempt=failed,resumed_pairs=resumed,
        epsilon_pixels=base.EPSILON,eta_pixels=base.ETA,point_max_splits=POINT_SPLITS,
        outer_call_cap="unbounded",repetitions=1,selected_image_groups=4,
        fewer_LC_calls=sum(r["n_calls"]<l["n_calls"] for l,r in zip(left,right)),
        equal_calls=sum(r["n_calls"]==l["n_calls"] for l,r in zip(left,right)),
        more_LC_calls=sum(r["n_calls"]>l["n_calls"] for l,r in zip(left,right)),
        median_pair_call_ratio=median([r["n_calls"]/l["n_calls"] for l,r in zip(left,right)]) if pairs else None,
        median_pair_chord_ratio=median([r["chord_calls"]/l["chord_calls"] for l,r in zip(left,right)]) if pairs else None,
        median_pair_time_ratio=median([r["seconds"]/l["seconds"] for l,r in zip(left,right)]) if pairs else None,
        seconds_this_attempt=time.perf_counter()-start,config_sha256=config_hash,
        selection_json=str(selection_path),output=str(output),
        interpretation="Descriptive comparison of the fixed geometry sample. Timing is one warmed serial pass; interval overlap is a consistency check, not a proof of numerical certification.")
    base.atomic_json(output/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    base.require(len(pairs)==len(rows),"RQ1 contains unresolved pairs; inspect them before analysis")
    print("RQ1 PAIRED RUN COMPLETE." if args.run else "RQ1 SMOKE CHECK COMPLETE.",flush=True)

if __name__=="__main__":main()
