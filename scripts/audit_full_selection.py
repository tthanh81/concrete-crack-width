"""Audit original midpoint selection versus fixed Gridline-centre membership on all records.
No masks, geometry, widths, cohorts or report files are changed.
"""
from pathlib import Path
from collections import Counter,defaultdict
from importlib.metadata import version
import argparse,csv,hashlib,json,sys,time
import numpy as np
from shapely.geometry import Polygon,Point,LineString,box
from shapely.ops import unary_union
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts/geometry_lib"))
from geometry_core import parts
from contours import logodds_to_polygons
INDEX=ROOT/"outputs/border_repair_cpu_v1/dataset_records.csv"
GEOMETRY=ROOT/"outputs/geometry_full_v1/geometry.csv"
OUT=ROOT/"outputs/selection_audit_full_v1"
TOL=1e-7

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def dump(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,allow_nan=False,indent=2),encoding="utf-8");tmp.replace(path)
def save(path,rows):
    tmp=path.with_suffix(".csv.tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(path)

def candidates_for(comps,A,B,centre):
    line=LineString([A,B]);point=Point(centre)
    choices=[]
    for j,Q in enumerate(comps):
        for seg in parts(Q.intersection(line),"LineString"):
            if seg.length<=TOL:continue
            mid=seg.interpolate(.5,normalized=True)
            if not Q.contains(mid):continue
            choices.append(dict(component=j,length_pixels=float(seg.length),
                Q_area_pixels2=float(Q.area),midpoint_distance_pixels=float(mid.distance(point)),
                segment_distance_pixels=float(seg.distance(point)),
                centre_strictly_inside_Q=bool(Q.contains(point)),
                centre_on_segment=bool(seg.distance(point)<=TOL),
                midpoint=list(mid.coords[0]),endpoints=[list(seg.coords[0]),list(seg.coords[-1])]))
    choices.sort(key=lambda c:(c["midpoint_distance_pixels"],-c["length_pixels"],c["component"]))
    for rank,c in enumerate(choices,1):c["rank_by_current_rule"]=rank
    return choices

def self_check():
    comps=[box(-50,-1,10,1),box(11,-1,12,1)]
    choices=candidates_for(comps,[-60,0],[20,0],[0,0])
    require(choices[0]["component"]==1,"Synthetic midpoint selection mismatch")
    anchored=[c for c in choices if c["centre_on_segment"] and c["centre_strictly_inside_Q"]]
    require(len(anchored)==1 and anchored[0]["component"]==0,"Centre membership check failed")
    boundary=candidates_for([box(0,-1,10,1)],[-20,0],[20,0],[0,0])[0]
    require(boundary["centre_on_segment"] and not boundary["centre_strictly_inside_Q"],"Boundary classification failed")
    require(not candidates_for([box(0,5,10,6)],[-20,0],[20,0],[0,0]),"No intersection classification failed")
    print("SELF-CHECK PASS: midpoint counterexample, strict centre, boundary and no intersection",flush=True)

def audit(row,old):
    base={k:row[k] for k in ["No","Profile","Series","Image_CSV","Image_TIFF","Gridline","Stage","day"]}
    base.update(inference_status=row["inference_status"],previous_geometry_status=old["status"],
                partial_ROI=row["roi_partially_outside_source"],source_npz=row["npz_path"])
    if row["inference_status"]=="no_detection":
        require(old["status"]=="no_detection","No-detection status mismatch")
        return dict(**base,audit_status="no_detection",candidates=[],component_count=0,selected_misses_centre=False)
    require(row["inference_status"]=="detected","Unexpected inference status")
    with np.load(row["npz_path"],allow_pickle=False) as z:
        require(str(z["Profile"].item())==row["Profile"],"Source Profile mismatch")
        require(int(z["No"].item())==int(row["No"]),"Source No mismatch")
        A=z["A_loc"].astype(float);B=z["B_loc"].astype(float);centre=z["p_grid_loc"].astype(float)
        outers,holes=logodds_to_polygons(z["merged_logits"])
    polys=[Polygon(o,h) for o,h in zip(outers,holes)]
    valid=[q for q in polys if q.is_valid and q.area>1e-9]
    comps=parts(unary_union(valid),"Polygon") if valid else []
    choices=candidates_for(comps,A,B,centre) if np.linalg.norm(B-A)>TOL else []
    anchored=[c for c in choices if c["centre_on_segment"] and c["centre_strictly_inside_Q"]]
    touching=[c for c in choices if c["centre_on_segment"]]
    require(len(anchored)<=1,"Multiple strict centre-containing intersection segments")
    if not choices:status="no_eligible_intersection"
    elif anchored:status="unique_centre_segment"
    elif touching:status="centre_on_boundary_review"
    elif len(choices)==1:status="centre_outside_mask_one_segment"
    else:status="centre_outside_mask_multiple_segments"
    if old["status"]=="valid":
        require(bool(choices),"Saved valid geometry without an eligible intersection")
        with np.load(old["geometry_npz"],allow_pickle=False) as z:
            require(np.allclose(z["p0"],choices[0]["midpoint"],atol=TOL,rtol=0),"Original selected midpoint identity mismatch")
            info=json.loads(str(z["info_json"].item()))
            require(np.isclose(info["segment_length"],choices[0]["length_pixels"],atol=TOL,rtol=1e-10),
                    "Original selected segment length mismatch")
    return dict(**base,audit_status=status,component_count=len(comps),
                centre_local=centre.tolist(),candidates=choices,
                selected_misses_centre=bool(anchored and anchored[0]["rank_by_current_rule"]!=1),
                centre_segment_rank=anchored[0]["rank_by_current_rule"] if anchored else None)

def flatten(r):
    choices=r["candidates"];first=choices[0] if choices else {}
    anchored=next((c for c in choices if c["centre_on_segment"] and c["centre_strictly_inside_Q"]),{})
    return dict(**{k:r[k] for k in ["No","Profile","Series","Image_CSV","Image_TIFF","Gridline","Stage","day",
        "inference_status","previous_geometry_status","partial_ROI","audit_status","component_count","selected_misses_centre"]},
        candidate_count=len(choices),selected_length_pixels=first.get("length_pixels",""),
        selected_midpoint_distance_pixels=first.get("midpoint_distance_pixels",""),
        selected_segment_distance_pixels=first.get("segment_distance_pixels",""),
        centre_segment_rank=anchored.get("rank_by_current_rule",""),
        centre_segment_length_pixels=anchored.get("length_pixels",""),
        source_npz=r["source_npz"])

def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true");mode.add_argument("--run",action="store_true")
    args=parser.parse_args();self_check()
    jobs=read(INDEX);geometry={r["Profile"]:r for r in read(GEOMETRY)}
    require(len(jobs)==19098 and len(geometry)==19098,"Expected full dataset")
    require(len({r["Profile"] for r in jobs})==19098,"Duplicate source identity")
    require(set(geometry)=={r["Profile"] for r in jobs},"Full geometry accounting mismatch")
    if args.check:
        names=[
          "CMd_0.23_2mths_Image2_Gridline2975-7924_Stage1",
          "CMd_0.23_2mths_Image5_Gridline1273-8200_Stage1",
          "CMd_0.23_2mths_Image5_Gridline1395-7000_Stage1",
          "CMd_0.28_2mths_Image11_Gridline2500-8883_Stage1"]
        selected=[r for r in jobs if r["Profile"] in names]
        require(len(selected)==4,"Missing diagnostic identities")
        results=[audit(r,geometry[r["Profile"]]) for r in selected]
        require(sum(r["selected_misses_centre"] for r in results)==3,"Four-case reproduction failed")
        require(sum(r["audit_status"]=="centre_outside_mask_one_segment" for r in results)==1,"Off-mask reproduction failed")
        # One fixed record per Series/Stage tests this audit beyond the four diagnostic examples.
        groups=defaultdict(list)
        for r in jobs:groups[(r["Series"],r["Stage"])].append(r)
        probes=[min(v,key=lambda r:int(r["No"])) for v in groups.values()]
        probes.extend(next(r for r in jobs if r["inference_status"]=="no_detection") for _ in range(1))
        for r in probes:audit(r,geometry[r["Profile"]])
        print("CHECK PASS: four known cases plus 25 fixed probes; no output dataset written.",flush=True)
        return
    config=dict(script_sha256=sha(__file__),index_sha256=sha(INDEX),geometry_csv_sha256=sha(GEOMETRY),
                geometry_core_sha256=sha(ROOT/"scripts/geometry_lib/geometry_core.py"),
                contours_sha256=sha(ROOT/"scripts/geometry_lib/contours.py"),
                versions={p:version(p) for p in ["numpy","shapely","contourpy"]},tolerance_pixels=TOL,
                diagnostic_only=True,centre_rule="strict Q interior and distance to finite intersection segment <=1e-7px",
                off_mask_policy="flag for review; do not choose a replacement",
                uses_MANwidth=False)
    OUT.mkdir(exist_ok=True);(OUT/"records").mkdir(exist_ok=True)
    if (OUT/"config.json").exists():require(json.loads((OUT/"config.json").read_text())==config,"Output config mismatch")
    else:dump(OUT/"config.json",config)
    start=time.perf_counter();rows=[];counts=Counter();resumed=0
    for i,row in enumerate(jobs,1):
        path=OUT/"records"/(row["Profile"]+".json")
        try:
            if path.exists():
                r=json.loads(path.read_text())
                require(r["Profile"]==row["Profile"],"Resume identity mismatch");resumed+=1
            else:
                r=audit(row,geometry[row["Profile"]]);dump(path,r)
        except Exception as exc:
            print("AUDIT FAILED:",row["Profile"],repr(exc),flush=True)
            raise
        rows.append(flatten(r));counts[r["audit_status"]]+=1
        if i%100==0 or i==len(jobs):
            print(f"AUDIT {i}/{len(jobs)} | missed_centre={sum(x['selected_misses_centre'] for x in rows)} | elapsed_min={(time.perf_counter()-start)/60:.1f}",flush=True)
    save(OUT/"audit.csv",rows)
    affected=[r for r in rows if r["selected_misses_centre"]]
    if affected:save(OUT/"selected_misses_centre.csv",affected)
    byseries=[]
    for series in sorted({r["Series"] for r in rows}):
        subset=[r for r in rows if r["Series"]==series]
        byseries.append(dict(Series=series,records=len(subset),
            selected_misses_centre=sum(r["selected_misses_centre"] for r in subset),
            centre_outside_mask=sum(r["audit_status"].startswith("centre_outside_mask") for r in subset),
            centre_on_boundary=sum(r["audit_status"]=="centre_on_boundary_review" for r in subset)))
    save(OUT/"by_series.csv",byseries)
    positions=defaultdict(list)
    for r in rows:positions[(r["Series"],r["Image_CSV"],r["Gridline"])].append(r)
    require(len(positions)==3183 and all(len(v)==6 for v in positions.values()),"Full position accounting failed")
    summary=dict(status="PASS",expected=19098,processed=len(rows),positions=len(positions),statuses=dict(counts),
        selected_misses_centre_records=len(affected),
        selected_misses_centre_positions=sum(any(r["selected_misses_centre"] for r in v) for v in positions.values()),
        previous_valid_selected_misses_centre=sum(r["previous_geometry_status"]=="valid" for r in affected),
        resumed=resumed,seconds=time.perf_counter()-start,original_results_unchanged=True,
        model_inference_started=False,geometry_rebuild_started=False,width_solves_started=False,
        uses_MANwidth=False,output=str(OUT))
    dump(OUT/"summary.json",summary);print(json.dumps(summary,indent=2),flush=True)
    print("FULL SELECTION AUDIT COMPLETE. No mask, geometry, width or cohort changed.",flush=True)
if __name__=="__main__":main()
