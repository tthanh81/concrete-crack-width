from pathlib import Path
from collections import defaultdict
from importlib.metadata import version
import argparse,csv,hashlib,json,math,os,sys
import numpy as np
from PIL import Image
from shapely.geometry import Polygon,Point
sys.path.insert(0,str(Path(__file__).with_name("geometry_lib")))
from contours import logodds_to_polygons

ROOT=Path(__file__).resolve().parents[1]
SCALE=3.96875
Image.MAX_IMAGE_PIXELS=None

def require(ok,msg):
    if not ok:raise ValueError(msg)

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path,value):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)

def save(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    temp.replace(path)

def key(r):return (r["Series"],int(r["Image_CSV"]),r["Gridline"])

def chord(vertices,p,theta):
    v=np.asarray(vertices,dtype=float)
    area=np.sum(v[:,0]*np.roll(v[:,1],-1)-v[:,1]*np.roll(v[:,0],-1))
    if area<0:v=v[::-1]
    edges=np.roll(v,-1,axis=0)-v
    normals=np.column_stack([-edges[:,1],edges[:,0]])/np.linalg.norm(edges,axis=1)[:,None]
    offsets=np.sum(normals*v,axis=1)
    slack=normals@p-offsets
    require(slack.min()>0,"Returned best point is not strictly inside S")
    direction=np.array([math.cos(theta),math.sin(theta)])
    dots=normals@direction
    pos=np.min(slack[dots<0]/(-dots[dots<0]))
    neg=np.min(slack[dots>0]/dots[dots>0])
    return p-neg*direction,p+pos*direction

def stage_data(row,geometry,width,with_image):
    g=geometry[row["Profile"]];w=width[row["Profile"]]
    require(g["status"]=="valid" and w["status"]=="converged","Diagnostic input is not eligible")
    require(g["geometry_sha256"]==w["geometry_sha256"],"Geometry identity mismatch")
    artifact=json.loads(Path(w["result_json"]).read_text(encoding="utf-8"))
    require(artifact["Profile"]==row["Profile"] and artifact["geometry_file_sha256"]==sha(g["geometry_npz"]),
            "Width source mismatch")
    answer=artifact["attempt_results"][-1]["result"]
    require(answer["status"]=="converged","Unfinished width result")
    require(np.isclose(answer["width_mid"]*SCALE,float(row["width_um"]),rtol=1e-12,atol=1e-8),
            "Accepted global width differs from plotted trajectory")
    with np.load(g["geometry_npz"],allow_pickle=False) as z:
        info=json.loads(str(z["info_json"].item()))
        vertices=z["S"].copy();outer=z["Q_outer"].copy()
        flat=z["Q_holes_xy"];offset=z["Q_holes_offsets"]
        holes=[flat[offset[i]:offset[i+1]].copy() for i in range(len(offset)-1)]
        a=z["a"].copy();b=z["b"].copy();p0=z["p0"].copy()
    p=np.asarray(answer["p_best"],dtype=float)
    e1,e2=chord(vertices,p,answer["theta_best"])
    length=float(np.linalg.norm(e2-e1))
    require(np.isclose(length,answer["u_best"],rtol=1e-8,atol=1e-7),
            "Displayed candidate chord differs from the stored point upper bound")
    Q=Polygon(outer,holes)
    distance1=float(Q.boundary.distance(Point(e1)))
    distance2=float(Q.boundary.distance(Point(e2)))
    candidate_cut=distance1>1e-4 or distance2>1e-4
    detail=dict(No=row["No"],Profile=row["Profile"],Series=row["Series"],Image_CSV=row["Image_CSV"],
        Image_TIFF=row["Image_TIFF"],Gridline=row["Gridline"],day=int(row["day"]),
        baseline_um=float(row["baseline_um"]),width_global_mid_um=float(row["width_um"]),
        L_um=float(row["L_um"]),U_um=float(row["U_um"]),CCR_percent=float(row["CCR_percent"]),
        CCR_lower=float(row["CCR_lower"]),CCR_upper=float(row["CCR_upper"]),
        Q_area_pixels2=float(info["Q_area"]),S_area_pixels2=float(info["S_area"]),
        area_fraction_S_Q=float(info["S_area"])/float(info["Q_area"]),
        Q_holes=int(info["Q_holes"]),cuts=int(info["cuts"]),r_G_pixels=float(info["r_G"]),
        Q_selected_segment_length_pixels=float(info["segment_length"]),
        retained_Gridline_fraction=float(info["retained_ratio"]),
        returned_point_chord_um=length*SCALE,endpoint1_distance_to_Q_boundary_pixels=distance1,
        endpoint2_distance_to_Q_boundary_pixels=distance2,
        returned_chord_touches_cut_edge=candidate_cut,
        p_best_local_x=float(p[0]),p_best_local_y=float(p[1]),
        source_npz=g["source_npz"],geometry_npz=g["geometry_npz"],result_json=w["result_json"])
    data=dict(row=row,vertices=vertices,Q_outer=outer,Q_holes=holes,a=a,b=b,p0=p0,
              p=p,e1=e1,e2=e2,distance1=distance1,distance2=distance2,length=length)
    if with_image:
        with np.load(g["source_npz"],allow_pickle=False) as z:
            origin=z["crop_origin_xy"].copy();x,y=map(int,origin)
            with Image.open(str(z["patch_source"].item())) as im:
                im.seek(int(z["tiff_page_index"]))
                patch=np.array(im.crop((x,y,x+640,y+640)).convert("RGB"))
            require(hashlib.sha256(patch.tobytes()).hexdigest()==z["patch_sha256"].item(),
                    "Source preview crop differs from the actual inference input")
            data.update(patch=patch,raw_A=z["A_loc"].copy(),raw_B=z["B_loc"].copy(),
                        all_contours=logodds_to_polygons(z["merged_logits"])[0])
    return detail,data

