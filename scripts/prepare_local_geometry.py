"""Prepare Q, convex S and affine G from the freshly computed local logits.
--preview: four complete six-stage sequences, a shifted-edge sequence, and
the flagged partial-ROI sequence. --run: every indexed record. No width solve.
"""
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime
from importlib.metadata import version
import argparse,csv,hashlib,json,os,sys,time,traceback
import numpy as np
sys.path.insert(0,str(Path(__file__).with_name("geometry_lib")))
from shapely.geometry import Polygon,LineString
from contours import logodds_to_polygons
from geometry_core import prepare
from width_algorithms import ConvexPolygon

ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/"outputs/border_repair_cpu_v1/dataset_records.csv"
PIXEL_SIZE=3.96875

def require(ok,msg):
    if not ok:raise ValueError(msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def json_value(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)

def json_text(data):
    return json.dumps(data,ensure_ascii=False,default=json_value)

def save_json(path,data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=json_value),encoding="utf-8")
    os.replace(tmp,path)

def selfcheck():
    rectangle=np.array([[0,0],[10,0],[10,4],[0,4]],float)
    record=dict(A_loc=[5,-2],B_loc=[5,6],p_grid_loc=[5,2],masks_xy=[rectangle],masks_holes=[[]])
    info,g=prepare(record,trim=.1)
    require(info["status"]=="valid","Rectangle fixture failed: "+str(info))
    require(np.isclose(info["S_area"],40) and np.isclose(info["B"],4),"Rectangle constants wrong")
    require(np.allclose(g["a"],[5,.4]) and np.allclose(g["b"],[5,3.6]),"Wrong affine G")
    require(np.isclose(info["r_G"],.4),"Wrong interior clearance")
    bad={**record,"A_loc":[5,2],"B_loc":[5,2]}
    require(prepare(bad)[0]["status"]=="gridline_degenerate","Degenerate Gridline not detected")
    empty={**record,"masks_xy":[],"masks_holes":[]}
    require(prepare(empty)[0]["status"]=="no_valid_mask","Missing masks not detected")
    distant={**record,"A_loc":[20,-2],"B_loc":[20,6],"p_grid_loc":[20,2]}
    require(prepare(distant)[0]["status"]=="no_intersection","Disjoint Gridline not detected")
    field=np.full((16,16),-20,dtype=np.float32)
    field[3:13,3:13]=2;field[6:10,6:10]=-2
    outers,holes=logodds_to_polygons(field)
    require(len(outers)==1 and len(holes[0])==1,"Contour holes were not preserved")
    require(Polygon(outers[0],holes[0]).is_valid,"Invalid contour fixture")
    require(logodds_to_polygons(np.full((16,16),-10,dtype=np.float32))[0]==[],
            "Negative logits produced a false domain")
    concave=np.array([[0,0],[8,0],[8,2],[2,2],[2,8],[0,8]],float)
    cres,cgeom=prepare(dict(A_loc=[1,-1],B_loc=[1,9],p_grid_loc=[1,4],
                           masks_xy=[concave],masks_holes=[[]]))
    require(cres["status"]=="valid","Concave fixture failed: "+str(cres))
    require(Polygon(cgeom["S"]).difference(Polygon(concave)).area<1e-8,
            "Concave fixture violates S subset Q")
    outer=np.array([[0,0],[10,0],[10,10],[0,10]],float)
    hole=np.array([[4,4],[4,6],[6,6],[6,4]],float)
    hres,hgeom=prepare(dict(A_loc=[2,-1],B_loc=[2,11],p_grid_loc=[2,5],
                           masks_xy=[outer],masks_holes=[[hole]]))
    require(hres["status"]=="valid","Hole-cut fixture failed: "+str(hres))
    require(Polygon(hgeom["S"]).difference(Polygon(outer,[hole])).area<1e-8,
            "Hole-cut fixture violates S subset Q")
    print("SELF-CHECK PASS: rectangle, G, clearance, missing masks, no intersection and hole contours",flush=True)

def preview_selection(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[(row["Series"],int(row["Image_TIFF"]),row["Gridline"])].append(row)
    complete={k:v for k,v in groups.items() if len(v)==6 and
              all(r["inference_status"]=="detected" for r in v)}
    selected=[]
    for series in sorted({r["Series"] for r in rows}):
        candidates=sorted(k for k,v in complete.items() if k[0]==series and
                          all(r["crop_policy"]=="original_centered_in_bounds" for r in v))
        require(candidates,"No complete original sequence: "+series)
        first_image=min(k[1] for k in candidates)
        candidates=[k for k in candidates if k[1]==first_image]
        selected.append(candidates[len(candidates)//2])
    edges=sorted(k for k,v in complete.items() if
                 all(r["crop_policy"]=="shifted_inside_source" for r in v) and
                 not any(r["roi_partially_outside_source"].lower()=="true" for r in v))
    require(edges,"No complete shifted-edge example")
    selected.append(edges[0])
    partial=sorted(k for k,v in groups.items() if
                   any(r["roi_partially_outside_source"].lower()=="true" for r in v))
    require(partial,"Flagged partial-ROI sequence is missing")
    selected.append(partial[0])
    result=[r for k in dict.fromkeys(selected) for r in sorted(groups[k],key=lambda r:int(r["Stage"]))]
    return result,selected

def calculate(row,trim):
    source=Path(row["npz_path"])
    info=None;geom=None
    with np.load(source,allow_pickle=False) as z:
        require(z["Profile"].item()==row["Profile"],"Source identity mismatch")
        require(z["run_config_sha256"].item()==row["run_config_sha256"],"Inference config mismatch")
        require(np.isclose(float(z["pixel_size_um"]),PIXEL_SIZE),"Pixel scale mismatch")
        record=dict(A_loc=z["A_loc"].copy(),B_loc=z["B_loc"].copy(),
                    p_grid_loc=z["p_grid_loc"].copy())
        field=z["merged_logits"].copy()
        require(field.shape==(640,640) and np.isfinite(field).all(),"Invalid logits")
        require(np.array_equal(z["mask"],field>0),"Logits/mask mismatch")
        status=str(z["inference_status"].item())
        require(status==row["inference_status"],"Inference status mismatch")
        if status=="no_detection":
            info=dict(status="no_detection",reason="No retained instance; width remains missing")
        else:
            outers,holes=logodds_to_polygons(field,level=0.0)
            record.update(masks_xy=outers,masks_holes=holes)
            info,geom=prepare(record,trim=trim)
        original_status=info["status"]
        partial=row["roi_partially_outside_source"].lower()=="true"
        info["geometry_status"]=original_status
        info["needs_geometry_review"]=partial
        if partial and original_status=="valid":
            info["status"]="review_partial_roi"
        info["source_npz_sha256"]=sha(source)
        info["source_patch_sha256"]=str(z["patch_sha256"].item())
        info["source_config_sha256"]=row["run_config_sha256"]
        info["crop_policy"]=row["crop_policy"]
        info["roi_partially_outside_source"]=partial
        info["crop_origin_xy"]=z["crop_origin_xy"].tolist()
        info["trim"]=trim
    if geom is not None:
        S=Polygon(geom["S"]);Q=Polygon(geom["Q_outer"],geom["Q_holes"])
        require(S.is_valid and Q.is_valid,"Invalid saved geometry")
        require(S.difference(Q).area<=max(1e-9,1e-10*S.area),"S not contained in Q")
        model=ConvexPolygon(geom["S"])
        constants=model.segment_data(geom["a"],geom["b"])
        require(constants["r_G"]>1e-7,"G is not strictly interior")
        require(S.contains(LineString([geom["a"],geom["b"]])),"G not contained in S")
        require(np.isclose(constants["Lf"],info["Lf"]),"Lipschitz constant mismatch")
        h=hashlib.sha256()
        for name in ["S","a","b"]:
            a=np.asarray(geom[name],dtype=np.float64)
            h.update(str(a.shape).encode());h.update(a.tobytes())
        info["geometry_sha256"]=h.hexdigest()
    return info,geom

def store_record(path,row,info,geom,config_sha):
    payload=dict(Profile=row["Profile"],No=int(row["No"]),info_json=json_text(info),
                 geometry_config_sha256=config_sha)
    if geom is not None:
        for k in ["Q_outer","S","a","b","p0","A","B_line","source_segment"]:
            payload[k]=np.asarray(geom[k],dtype=np.float64)
        lengths=[len(h) for h in geom["Q_holes"]]
        payload["Q_holes_xy"]=np.concatenate(geom["Q_holes"]) if lengths else np.empty((0,2))
        payload["Q_holes_offsets"]=np.r_[0,np.cumsum(lengths)].astype(np.int64)
    temp=path.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:np.savez_compressed(stream,**payload)
    os.replace(temp,path)

def export_table(path,rows):
    fields=["No","Profile","Series","Image_CSV","Image_TIFF","Gridline","Stage","day",
            "status","geometry_status","needs_geometry_review","crop_policy","roi_partially_outside_source",
            "Q_area","S_area","Q_holes","cuts","r_G","Lf","B","retained_ratio",
            "reason","geometry_npz","source_npz","geometry_sha256"]
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader();writer.writerows(rows)
    os.replace(temp,path)


def plot_preview(table,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8})
    Image.MAX_IMAGE_PIXELS=None
    groups=defaultdict(list)
    for row in table:groups[(row["Series"],row["Image_TIFF"],row["Gridline"])].append(row)
    folder=out/"figures";folder.mkdir(exist_ok=True)
    for (series,image,gridline),sequence in groups.items():
        sequence=sorted(sequence,key=lambda r:int(r["Stage"]))
        fig,axs=plt.subplots(2,6,figsize=(15,5.4),layout="constrained")
        for col,row in enumerate(sequence):
            with np.load(row["source_npz"],allow_pickle=False) as z:
                x,y=map(int,z["crop_origin_xy"])
                with Image.open(str(z["patch_source"].item())) as im:
                    im.seek(int(z["tiff_page_index"]))
                    patch=np.array(im.crop((x,y,x+640,y+640)).convert("RGB"))
                require(hashlib.sha256(patch.tobytes()).hexdigest()==z["patch_sha256"].item(),
                        "Preview patch does not match the inference input")
                outers,holes=logodds_to_polygons(z["merged_logits"])
                A=z["A_loc"];B=z["B_loc"];p_grid=z["p_grid_loc"]
            for ax in axs[:,col]:
                ax.imshow(patch);ax.set(xlim=(-1,640),ylim=(640,-1),xticks=[],yticks=[])
            axs[0,col].set_title("Day "+row["day"])
            ax=axs[1,col]
            for q in outers:
                ax.plot(np.r_[q[:,0],q[0,0]],np.r_[q[:,1],q[0,1]],color="#368cff",lw=.8)
            for hs in holes:
                for h in hs:ax.plot(np.r_[h[:,0],h[0,0]],np.r_[h[:,1],h[0,1]],color="#368cff",lw=.7)
            ax.plot([A[0],B[0]],[A[1],B[1]],"--",color="white",alpha=.7,lw=.7)
            ax.plot(*p_grid,"+",color="white",ms=5)
            with np.load(row["geometry_npz"],allow_pickle=False) as z:
                info=json.loads(str(z["info_json"].item()))
                if "S" in z.files:
                    s=z["S"];a=z["a"];b=z["b"];p=z["p0"]
                    ax.fill(s[:,0],s[:,1],color="#20f4ce",alpha=.28)
                    ax.plot(np.r_[s[:,0],s[0,0]],np.r_[s[:,1],s[0,1]],color="#20f4ce",lw=1.3)
                    ax.plot([a[0],b[0]],[a[1],b[1]],color="#ffe45e",lw=1.5)
                    ax.plot(*p,"o",color="#ff64c8",ms=3)
            ax.set_title(info["status"],fontsize=7)
        fig.suptitle(series+" | TIFF "+str(image)+" | Gridline "+gridline+
                     "\nQ: blue; S: turquoise; G: yellow; p0: pink; Gridline and its midpoint: white")
        fig.savefig(folder/(series+"_TIFF"+str(image)+"_"+gridline+".png"),dpi=170)
        plt.close(fig)
    print("PREVIEW FIGURES:",folder,flush=True)

def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    selfcheck()
    with INDEX.open(encoding="utf-8-sig",newline="") as stream:allrows=list(csv.DictReader(stream))
    require(len(allrows)==19098 and len({r["Profile"] for r in allrows})==19098,
            "Dataset index is incomplete or duplicated")
    rows,selection=preview_selection(allrows) if args.preview else (allrows,[])
    out=ROOT/"outputs"/("geometry_preview_v1" if args.preview else "geometry_full_v1")
    lib=Path(__file__).with_name("geometry_lib")
    config=dict(stage="geometry",input_index_sha256=sha(INDEX),trim=.1,
        contour_level=0.0,contour_padding_logit=-20.0,
        contour_source="saved merged instance logits; positive-region contour with holes",
        component_rule="nearest interior segment midpoint to original Gridline midpoint; then longest segment",
        partial_ROI_rule="retain geometry and flag for review; exclude from automatic width solve until reviewed",
        code_sha256={str(p):sha(p) for p in [Path(__file__),*sorted(lib.glob("*.py"))]},
        versions={n:version(n) for n in ["numpy","shapely","contourpy"]},
        selected_sequences=selection,expected_records=len(rows),uses_MANwidth=False)
    # Normalize tuples before comparing a JSON receipt on resume.
    config=json.loads(json_text(config))
    digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if out.exists():
        require((out/"config.json").exists() and
                json.loads((out/"config.json").read_text(encoding="utf-8"))==config,
                "Geometry output configuration changed; choose a new version")
    else:
        out.mkdir(parents=True,exist_ok=False);save_json(out/"config.json",config)
    folder=out/"records";folder.mkdir(exist_ok=True)
    counts=Counter();table=[];start=time.perf_counter()
    with (out/"events.jsonl").open("a",encoding="utf-8",buffering=1) as log:
        for n,row in enumerate(rows,1):
            file=folder/(row["Profile"]+".npz")
            if file.exists():
                with np.load(file,allow_pickle=False) as z:
                    require(z["geometry_config_sha256"].item()==digest,"Geometry checkpoint mismatch")
                    require(z["Profile"].item()==row["Profile"],"Geometry identity mismatch")
                    info=json.loads(str(z["info_json"].item()))
                    require(info["source_npz_sha256"]==sha(row["npz_path"]),"Source mask changed")
            else:
                tick=time.perf_counter()
                try:info,geom=calculate(row,.1)
                except Exception as exc:
                    info=dict(status="record_error",geometry_status="record_error",
                              reason=repr(exc),traceback=traceback.format_exc(),
                              source_npz_sha256=sha(row["npz_path"]))
                    geom=None
                store_record(file,row,info,geom,digest)
                log.write(json_text(dict(Profile=row["Profile"],status=info["status"],
                                         seconds=time.perf_counter()-tick))+"\n")
            counts[info["status"]]+=1
            table.append(dict(row,**{k:v for k,v in info.items() if k not in row},
                              geometry_npz=str(file),source_npz=row["npz_path"]))
            if n%25==0 or n==len(rows):
                print(f"GEOMETRY {n}/{len(rows)} | "+str(dict(counts)),flush=True)
                export_table(out/"geometry.csv",table)
        export_table(out/"geometry.csv",table)
    summary=dict(expected=len(rows),processed=len(table),statuses=dict(counts),
                 partial_ROI_records=sum(r["roi_partially_outside_source"].lower()=="true" for r in rows),
                 seconds=time.perf_counter()-start,geometry_config_sha256=digest,
                 output=str(out),width_calculation_started=False)
    save_json(out/"summary.json",summary)
    if args.preview:plot_preview(table,out)
    print(json.dumps(summary,indent=2),flush=True)
    require(counts["record_error"]==0,"Record errors need inspection before proceeding")
    print("GEOMETRY COMPLETE. No width was calculated.",flush=True)

if __name__=="__main__":main()
