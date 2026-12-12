"""Local verification of Alg1, Alg2 and the compiled point-width backend.
Reads fresh local geometry; it never imports archived width results.
No full application run is performed.
"""
from pathlib import Path
from collections import defaultdict,Counter
from importlib.metadata import version
import csv,hashlib,json,math,os,platform,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).with_name("width_lib")))
from width_algorithms import Disk,ConvexPolygon,point_width,algorithm2,upper_envelope

ROOT=Path(__file__).resolve().parents[1]
GEOMETRY=ROOT/"outputs/geometry_full_v1/geometry.csv"
OUT=ROOT/"outputs/width_verification_v1"
EPSILON=.25
ETA=.1
PIXEL_SIZE=3.96875

def require(ok,msg):
    if not ok:raise ValueError(msg)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def close(a,b):
    return np.isclose(a,b,rtol=1e-12,atol=1e-8)

def compare_point(a,b,label):
    require(a["status"]==b["status"]=="converged","Point solve failed: "+label)
    for k in ["ell","u","theta"]:
        require(close(a[k],b[k]),f"Backend value differs: {label}, {k}: {a[k]} vs {b[k]}")
    for k in ["calls","splits"]:
        require(a[k]==b[k],f"Backend work count differs: {label}, {k}")
    return dict(label=label,status="PASS",ell_python=a["ell"],u_python=a["u"],
                ell_numba=b["ell"],u_numba=b["u"],calls=a["calls"],splits=a["splits"])

def compare_outer(a,b,label):
    require(a["status"]==b["status"]=="converged","Alg2 solve failed: "+label)
    for k in ["L","U","width_mid","t_best"]:
        require(close(a[k],b[k]),f"Alg2 backend value differs: {label}, {k}")
    for k in ["n_calls","splits","chord_calls","point_splits"]:
        require(a[k]==b[k],f"Alg2 backend work count differs: {label}, {k}")
    require(a["gap"]<=EPSILON+1e-8 and b["gap"]<=EPSILON+1e-8,"Alg2 gap exceeds epsilon")
    return dict(label=label,status="PASS",L=a["L"],U=a["U"],
                n_calls=a["n_calls"],chord_calls=a["chord_calls"])

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    logpath=OUT/"verification.log"
    events=[]
    def say(text):
        print(text,flush=True)
        events.append(text)
        logpath.write_text("\n".join(events)+"\n",encoding="utf-8")
    start=time.perf_counter()
    # Remove an old success receipt from the current view by archiving it.
    receipt=OUT/"verification.json"
    if receipt.exists():
        prior=OUT/("verification.previous."+str(time.time_ns())+".json")
        os.replace(receipt,prior)
    with GEOMETRY.open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    require(len(rows)==19098,"Incomplete geometry table")
    counts=Counter(r["status"] for r in rows)
    require(counts["valid"]==16010,"Geometry cohort changed; inspect before verification")
    require(not counts["record_error"],"Unresolved record read errors")
    say("INPUT: 19098 accounted records; 16010 valid geometries")

    analytic=[]
    for p in [(0.,0.),(.3,.2),(.7,0.)]:
        answer=point_width(Disk(),p,eta=.02,partition="angle",trace=False)
        exact=2*math.sqrt(1-p[0]**2-p[1]**2)
        require(answer["status"]=="converged","Disk point solve did not converge")
        require(answer["ell"]<=exact+1e-10 and answer["u"]>=exact-1e-10,"Disk bounds miss exact width")
        require(answer["gap"]<=.02+1e-10,"Disk gap exceeds test tolerance")
        analytic.append(dict(point=p,exact=exact,L=answer["ell"],U=answer["u"]))
    say("PASS 1: Alg1 bounds contain the analytic disk widths (3 points)")

    points={t:dict(ell=1-(t-.3)**2-.005,u=1-(t-.3)**2+.005)
            for t in [0.,.25,.5,1.]}
    ts=sorted(points)
    for x,y in zip(ts,ts[1:]):
        ul,_=upper_envelope(points,x,y,1.4,1.,False)
        uc,_=upper_envelope(points,x,y,1.4,1.,True)
        best=min(y,max(x,.3))
        exact=1-(best-.3)**2
        require(uc<=ul+1e-12,"Concavity bound exceeds the Lipschitz-only envelope")
        require(uc>=exact-1e-12,"Concavity envelope excludes the exact interval maximum")
    say("PASS 2: concavity envelopes with inexact point values contain known maxima")

    a=np.array([-.6,.2]);b=np.array([.2,.2])
    rg=1-max(np.linalg.norm(a),np.linalg.norm(b))
    disk_outer=[]
    for concavity in [False,True]:
        answer=algorithm2(Disk(),a,b,epsilon=.05,eta=.01,Lf=2*np.linalg.norm(b-a)/rg,
                          B=2.,concavity=concavity,max_calls=4097,trace=False)
        exact=2*math.sqrt(1-.2**2)
        require(answer["status"]=="converged","Analytic Alg2 fixture did not converge")
        require(answer["L"]<=exact+1e-9 and answer["U"]>=exact-1e-9,"Alg2 bounds miss analytic maximum")
        disk_outer.append(dict(configuration=answer["configuration"],L=answer["L"],U=answer["U"],
                               exact=exact,n_calls=answer["n_calls"]))
    say("PASS 3: both Alg2 configurations contain the analytic disk-segment maximum")

    rectangle=ConvexPolygon([[0,0],[10,0],[10,4],[0,4]])
    pairs=[]
    # First compiled call includes JIT; verification timings are not RQ1 timings.
    for i,p in enumerate([[5,2],[2,2],[8,1]],1):
        py=point_width(rectangle,p,ETA,partition="angle",backend="python",trace=False)
        nb=point_width(rectangle,p,ETA,partition="angle",backend="numba",trace=False)
        pairs.append(compare_point(py,nb,"rectangle_"+str(i)))
    say("PASS 4: Python and Numba match bounds, angle and work counts on rectangle cases")

    byseries=defaultdict(list)
    for row in rows:
        if row["status"]=="valid":byseries[row["Series"]].append(row)
    selected=[]
    for series,rs in sorted(byseries.items()):
        rs=sorted(rs,key=lambda r:int(r["No"]))
        selected.extend([rs[0],rs[-1]])
    # Eight independently identified actual cases; no performance-based selection.
    snapshots=[]
    for row in selected:
        with np.load(row["geometry_npz"],allow_pickle=False) as z:
            info=json.loads(str(z["info_json"].item()))
            require(info["status"]=="valid" and not info["needs_geometry_review"],
                    "Selected geometry is not eligible")
            S=ConvexPolygon(z["S"]);aa=z["a"].copy();bb=z["b"].copy()
            constants=S.segment_data(aa,bb)
            for name in ["r_G","Lf","B"]:
                require(close(constants[name],info[name]),"Saved geometry constants disagree: "+name)
            p=aa+.5*(bb-aa)
            py=point_width(S,p,ETA,partition="angle",backend="python",trace=False)
            nb=point_width(S,p,ETA,partition="angle",backend="numba",trace=False)
            pairs.append(compare_point(py,nb,row["Profile"]))
            snapshots.append((row,S,aa,bb,constants))
        say("PASS POINT "+str(len(snapshots))+"/8: "+row["Profile"])

    outer=[]
    # Use one actual case per Series, with both point backends.
    for row,S,aa,bb,constants in snapshots[::2]:
        options=dict(epsilon=EPSILON,eta=ETA,Lf=constants["Lf"],B=constants["B"],
                     concavity=True,max_calls=257,point_max_splits=200000,trace=False)
        py=algorithm2(S,aa,bb,point_backend="python",**options)
        nb=algorithm2(S,aa,bb,point_backend="numba",**options)
        outer.append(compare_outer(py,nb,row["Profile"]))
        say("PASS OUTER "+str(len(outer))+"/4: "+row["Profile"])

    sources=[Path(__file__),*sorted(Path(__file__).with_name("width_lib").glob("*.py"))]
    audit=dict(status="PASS",geometry_records=len(rows),eligible_geometries=counts["valid"],
        excluded_statuses={k:v for k,v in counts.items() if k!="valid"},
        epsilon_pixels=EPSILON,eta_pixels=ETA,pixel_size_um=PIXEL_SIZE,
        exact_disk_point_tests=analytic,exact_disk_Alg2_tests=disk_outer,
        point_backend_comparisons=pairs,outer_backend_comparisons=outer,
        selected_profiles=[r["Profile"] for r in selected],
        geometry_csv_sha256=sha(GEOMETRY),
        versions={n:version(n) for n in ["numpy","numba","llvmlite"]},
        python=platform.python_version(),platform=platform.platform(),
        code_sha256={str(p):sha(p) for p in sources},seconds=time.perf_counter()-start,
        scope="Numerical regression checks; not an interval-arithmetic certificate and not RQ1 performance results",
        full_width_run_started=False)
    temp=receipt.with_suffix(".json.tmp")
    temp.write_text(json.dumps(audit,indent=2),encoding="utf-8")
    os.replace(temp,receipt)
    say("ALL WIDTH CHECKS PASS")
    say("Saved: "+str(receipt))
    say("Full 16010-case width calculation has NOT started.")

if __name__=="__main__":
    main()
