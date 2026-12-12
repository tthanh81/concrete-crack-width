"""Rebuild the six centre-priority selection cases; original artifacts are preserved."""
from pathlib import Path
from collections import Counter
import argparse,csv,hashlib,json,sys,time
import numpy as np
from shapely.geometry import Polygon,Point
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"));sys.path.insert(0,str(ROOT/"scripts/geometry_lib"))
import prepare_local_geometry as legacy
from geometry_core_centre_v2 import prepare
from audit_full_selection import self_check as audit_selfcheck
OUT=ROOT/"outputs/geometry_centre_v2"
PARENT=ROOT/"outputs/geometry_full_v1"
AUDIT=ROOT/"outputs/selection_audit_full_v1"
INDEX=ROOT/"outputs/border_repair_cpu_v1/dataset_records.csv"
def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    temp.replace(path)
def selfcheck():
    audit_selfcheck()
    legacy.prepare=prepare;legacy.selfcheck()
    rectangles=[np.array([[-50,-1],[10,-1],[10,1],[-50,1]]),
                np.array([[11,-1],[12,-1],[12,1],[11,1]])]
    info,g=prepare(dict(A_loc=[-60,0],B_loc=[20,0],p_grid_loc=[0,0],masks_xy=rectangles,masks_holes=[[],[]]))
    require(info["status"]=="valid" and np.isclose(info["segment_length"],60),"Centre priority fixture failed")
    require(Polygon(g["Q_outer"]).contains(Point(0,0)),"Chosen Q does not contain centre")
    print("CENTRE PRIORITY SELF-CHECK PASS; p0 remains selected-segment midpoint",flush=True)
def plot(row,newpath,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    Image.MAX_IMAGE_PIXELS=None
    with np.load(row["npz_path"],allow_pickle=False) as z:
        x,y=map(int,z["crop_origin_xy"])
        with Image.open(str(z["patch_source"].item())) as im:
            im.seek(int(z["tiff_page_index"]))
            patch=np.array(im.crop((x,y,x+640,y+640)).convert("RGB"))
        require(hashlib.sha256(patch.tobytes()).hexdigest()==str(z["patch_sha256"].item()),"Preview source mismatch")
        A=z["A_loc"];B=z["B_loc"];centre=z["p_grid_loc"]
    fig,axs=plt.subplots(1,3,figsize=(13,4.8),layout="constrained")
    for ax in axs:
        ax.imshow(patch);ax.set(xlim=(0,640),ylim=(640,0),xticks=[],yticks=[])
        ax.plot(*np.array([A,B]).T,"w--",lw=.8)
        ax.plot(*centre,"w+",ms=6)
    axs[0].set_title("Actual inference RGB | original Gridline centre")
    for ax,path,title in [(axs[1],PARENT/"records"/(row["Profile"]+".npz"),"Original midpoint rule"),
                          (axs[2],newpath,"Centre priority")]:
        with np.load(path,allow_pickle=False) as z:
            info=json.loads(str(z["info_json"].item()))
            q=z["Q_outer"];s=z["S"];a=z["a"];b=z["b"];p=z["p0"]
            ax.plot(*q.T,color="#368cff",lw=.9)
            ax.fill(s[:,0],s[:,1],color="#20f4ce",alpha=.3)
            ax.plot(*np.vstack([s,s[0]]).T,color="#20f4ce",lw=1.3)
            ax.plot(*np.array([a,b]).T,color="#ffe45e",lw=1.5)
            ax.plot(*p,"o",color="#ff64c8",ms=3)
            ax.set_title(title+"\nsegment = "+f"{info['segment_length']:.3f} px | cuts = {info['cuts']}")
    fig.suptitle(row["Profile"]+"\nQ blue; S turquoise; G yellow; p0 pink. No width calculated.",fontsize=10)
    fig.savefig(out/"figures"/(row["Profile"]+".png"),dpi=170);plt.close(fig)
def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true");mode.add_argument("--run",action="store_true")
    args=parser.parse_args();selfcheck()
    old=read(PARENT/"geometry.csv");jobs=read(INDEX);audit=read(AUDIT/"audit.csv")
    require(len(old)==len(jobs)==len(audit)==19098,"Incomplete source dataset")
    byold={r["Profile"]:r for r in old};byaudit={r["Profile"]:r for r in audit}
    require(len(byold)==len(byaudit)==19098,"Duplicated input identities")
    require(set(byold)==set(byaudit)=={r["Profile"] for r in jobs},"Dataset identities differ")
    affected=[r for r in jobs if byaudit[r["Profile"]]["selected_misses_centre"].lower()=="true"]
    require(len(affected)==6 and all(byold[r["Profile"]]["status"]=="valid" for r in affected),"Expected exactly six valid affected records")
    config=dict(stage="geometry_centre_v2",parent_table_sha256=legacy.sha(PARENT/"geometry.csv"),
        source_index_sha256=legacy.sha(INDEX),audit_table_sha256=legacy.sha(AUDIT/"audit.csv"),
        code_sha256={str(p):legacy.sha(p) for p in [Path(__file__),ROOT/"scripts/geometry_lib/geometry_core_centre_v2.py",
            ROOT/"scripts/geometry_lib/geometry_core.py",ROOT/"scripts/prepare_local_geometry.py"]},
        selection_rule="Prefer unique intersection segment containing the original Gridline centre strictly inside Q; otherwise retain original midpoint ranking and flag centre-outside-mask",
        unchanged="p0=chosen segment midpoint; original convex cutting; trim0.1; contours0; pixel scale3.96875",
        affected_profiles=[r["Profile"] for r in affected],uses_MANwidth=False)
    digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if args.run:
        OUT.mkdir(exist_ok=True);(OUT/"records").mkdir(exist_ok=True);(OUT/"figures").mkdir(exist_ok=True)
        if (OUT/"config.json").exists():require(json.loads((OUT/"config.json").read_text())==config,"Output configuration differs")
        else:legacy.save_json(OUT/"config.json",config)
    replacement={};start=time.perf_counter()
    for i,row in enumerate(affected,1):
        profile=row["Profile"]
        with np.load(byold[profile]["geometry_npz"],allow_pickle=False) as z:
            parentinfo=json.loads(str(z["info_json"].item()))
        require(parentinfo["source_npz_sha256"]==legacy.sha(row["npz_path"]),"Inference source changed")
        info,geom=legacy.calculate(row,.1)
        require(info["status"]=="valid" and geom is not None,"Revised geometry needs review: "+profile+" "+str(info))
        with np.load(row["npz_path"],allow_pickle=False) as z:centre=z["p_grid_loc"].astype(float)
        Q=Polygon(geom["Q_outer"],geom["Q_holes"])
        require(Q.contains(Point(centre)),"Revised selected Q misses original centre")
        candidate=json.loads((AUDIT/"records"/(profile+".json")).read_text())
        anchored=[c for c in candidate["candidates"] if c["centre_on_segment"] and c["centre_strictly_inside_Q"]]
        require(len(anchored)==1 and np.allclose(geom["p0"],anchored[0]["midpoint"],atol=1e-7,rtol=0),"Revised candidate identity mismatch")
        require(info["geometry_sha256"]!=byold[profile]["geometry_sha256"],"Revised geometry unexpectedly unchanged")
        info.update(selection_rule=config["selection_rule"],parent_geometry_sha256=byold[profile]["geometry_sha256"],
                    selection_audit_status=byaudit[profile]["audit_status"])
        print(f"REBUILD {i}/6 | {profile} | valid | segment_px={info['segment_length']:.6f}",flush=True)
        if args.run:
            path=OUT/"records"/(profile+".npz")
            if path.exists():
                with np.load(path,allow_pickle=False) as z:
                    require(str(z["geometry_config_sha256"].item())==digest,"Existing revised artifact config differs")
                    saved=json.loads(str(z["info_json"].item()))
                    require(saved["geometry_sha256"]==info["geometry_sha256"],"Repeated geometry differs")
                info=saved
            else:legacy.store_record(path,row,info,geom,digest)
            replacement[profile]=dict(row,**{k:v for k,v in info.items() if k not in row},
                    geometry_npz=str(path),source_npz=row["npz_path"])
            plot(row,path,OUT)
    if args.check:
        print("CHECK PASS: all six revised geometries valid; source identities and centre-segment selection agree. No dataset written.",flush=True)
        return
    table=[]
    for row in old:
        profile=row["Profile"];r=dict(row)
        if profile in replacement:
            new=replacement[profile]
            for k in row:r[k]=new.get(k,"")
        r["selection_audit_status"]=byaudit[profile]["audit_status"]
        r["selection_corrected"]=profile in replacement
        r["geometry_source_version"]="centre_v2" if profile in replacement else "original_v1"
        table.append(r)
    require(len(table)==19098 and sum(r["selection_corrected"] for r in table)==6,"Combined table accounting mismatch")
    preserved=[r for r in table if not r["selection_corrected"]]
    require(all(all(r[k]==byold[r["Profile"]][k] for k in byold[r["Profile"]]) for r in preserved),"Parent table row changed")
    save(OUT/"geometry.csv",table)
    save(OUT/"changed_records.csv",[r for r in table if r["selection_corrected"]])
    summary=dict(status="PASS",expected_records=19098,processed=19098,parent_rows_preserved=len(preserved),
        revised_records=6,statuses=dict(Counter(r["status"] for r in table)),
        centre_outside_mask_records=sum(r["selection_audit_status"].startswith("centre_outside_mask") for r in table),
        original_files_unchanged=True,model_inference_started=False,width_calculation_started=False,
        old_widths_for_changed_records_need_replacement=True,geometry_config_sha256=digest,
        output=str(OUT),seconds=time.perf_counter()-start)
    legacy.save_json(OUT/"summary.json",summary);print(json.dumps(summary,indent=2),flush=True)
    print("CENTRE GEOMETRY COMPLETE. Six widths must be recalculated before updating analysis.",flush=True)
if __name__=="__main__":main()
