"""RQ1 audit and LC-only longitudinal/stability analysis of fresh local results.
No optimization, inference, report editing, independence-based tests or CI.
"""
from pathlib import Path
from collections import defaultdict,Counter
from importlib.metadata import version
import argparse,csv,hashlib,json,math,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/analysis_lc_centre_v2"
WIDTH=ROOT/"outputs/width_lc_centre_v2"
GEO=ROOT/"outputs/geometry_centre_v2"
RQ1=ROOT/"outputs/rq1_pairs_v1"
DAYS={1:0,2:2,3:4,4:7,5:14,6:28}
SERIES=["CMd_0.23_2mths","CMd_0.23_20mths","CMd_0.28_2mths","CMd_0.28_20mths"]
KEY=["Series","Image_CSV","Gridline"]
SCALE=3.96875

def require(ok,msg):
    if not ok:raise ValueError(msg)

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump_json(path,value):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)

def save(name,rows):
    path=OUT/"tables"/(name+".csv")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    require(fields,"Empty output table: "+name)
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    temp.replace(path)

def key(r):return (r["Series"],int(r["Image_CSV"]),r["Gridline"])

def ccr(w0,wt):return 100*(w0-wt)/w0 if w0>0 else None

def weighted_mean(rows,metric,weight):
    if not rows:return None
    if weight=="Gridline":return float(np.mean([r[metric] for r in rows]))
    images=defaultdict(list)
    for r in rows:images[r["Image_CSV"]].append(r[metric])
    return float(np.mean([np.mean(x) for x in images.values()]))

def stats(values):
    a=np.asarray(values,dtype=float)
    require(len(a)>0 and np.isfinite(a).all(),"Invalid descriptive values")
    return dict(n_values=len(a),mean=float(a.mean()),median=float(np.median(a)),
        p05=float(np.quantile(a,.05)),p25=float(np.quantile(a,.25)),
        p75=float(np.quantile(a,.75)),p95=float(np.quantile(a,.95)),
        minimum=float(a.min()),maximum=float(a.max()))

def selfcheck():
    require(ccr(0,10) is None,"Zero denominator must stay missing")
    require(ccr(10,20)==-100 and ccr(10,0)==100 and ccr(10,10)==0,"CCR identities failed")
    fixture=[dict(Image_CSV=1,x=0),dict(Image_CSV=1,x=100),dict(Image_CSV=2,x=0)]
    require(np.isclose(weighted_mean(fixture,"x","Gridline"),100/3),"Gridline weights wrong")
    require(weighted_mean(fixture,"x","Image")==25,"Image weights wrong")
    baselines=np.array([10,100]);widths=np.array([20,50]);individual=100*(baselines-widths)/baselines
    ratio=100*(baselines-widths).sum()/baselines.sum()
    require(not np.isclose(individual.mean(),ratio),"Mean CCR confused with ratio of sums")
    require(np.isclose(np.average(individual,weights=baselines),ratio),"Weighted CCR identity failed")
    w=np.array([100,80,70,75,60,50]);decreases=w[:-1]-w[1:]
    require(decreases.sum()==w[0]-w[-1],"Interval decreases do not telescope")
    print("ANALYSIS SELF-CHECK PASS: missing/negative CCR, weights and interval identities",flush=True)

def audit_rq1():
    summary=json.loads((RQ1/"summary.json").read_text())
    config=json.loads((RQ1/"config.json").read_text())
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    require(summary["completed_pairs"]==72 and summary["unresolved_pairs"]==0,"Incomplete RQ1")
    pairs=read_csv(RQ1/"pairs.csv")
    require(len(pairs)==72 and len({r["Profile"] for r in pairs})==72,"Duplicate/incomplete RQ1 pairs")
    for row in pairs:
        p=json.loads(Path(row["pair_json"]).read_text(encoding="utf-8"))
        require(p["Profile"]==row["Profile"] and p["config_sha256"]==config_hash,"RQ1 identity mismatch")
        left=p["runs"]["L"]["result"];right=p["runs"]["LC"]["result"]
        for label,answer in [("L",left),("LC",right)]:
            require(answer["configuration"]==label and answer["status"]=="converged","RQ1 status mismatch")
            require(answer["epsilon"]==.25 and answer["eta"]==.1,"RQ1 tolerance mismatch")
            require(answer["gap"]<=.25+1e-8,"RQ1 gap too large")
            require(all(q["status"]=="converged" and q["gap"]<=.1+1e-8
                        for q in answer["points"].values()),"Unfinished RQ1 point solve")
        require(max(left["L"],right["L"])<=min(left["U"],right["U"])+1e-7,"RQ1 intervals do not overlap")
        for col,name in [("calls","n_calls"),("chords","chord_calls")]:
            require(int(row[col+"_L"])==left[name] and int(row[col+"_LC"])==right[name],"RQ1 table count mismatch")
    lc=np.array([int(p["calls_LC"]) for p in pairs])
    l=np.array([int(p["calls_L"]) for p in pairs])
    chord_ratio=np.array([int(p["chords_LC"])/int(p["chords_L"]) for p in pairs])
    time_ratio=np.array([float(p["seconds_LC"])/float(p["seconds_L"]) for p in pairs])
    result=dict(pairs=72,fewer_LC_calls=int((lc<l).sum()),equal_calls=int((lc==l).sum()),
        more_LC_calls=int((lc>l).sum()),median_pair_call_ratio=float(np.median(lc/l)),
        median_pair_chord_ratio=float(np.median(chord_ratio)),median_pair_time_ratio=float(np.median(time_ratio)),
        timing_repetitions=config["repetitions"],sample_scope="Four CSV Image1 groups; fixed geometric sample",
        timing_note="One warmed serial pass; descriptive runtime comparison only")
    for field in ["fewer_LC_calls","equal_calls","more_LC_calls","median_pair_call_ratio",
                  "median_pair_chord_ratio","median_pair_time_ratio"]:
        require(np.isclose(result[field],summary[field],rtol=1e-12,atol=1e-12),"RQ1 summary mismatch: "+field)
    return result,pairs

def load_inputs():
    original=read_csv(GEO/"geometry.csv")
    raw=read_csv(WIDTH/"results.csv")
    sources=read_csv(WIDTH/"record_sources.csv")
    require(len(original)==19098 and len({r["No"] for r in original})==19098,"Invalid geometry coverage")
    require(len(raw)==16010 and len(sources)==16010,"Incomplete LC input")
    g={r["No"]:r for r in original};source={r["No"]:r for r in sources}
    require(set(source)=={r["No"] for r in raw}=={r["No"] for r in original if r["status"]=="valid"},
            "Width cohort does not match valid geometry")
    rows=[]
    for r in raw:
        require(r["status"]=="converged","Unconverged width cannot enter analysis")
        require(r["Profile"]==g[r["No"]]["Profile"]==source[r["No"]]["Profile"],"Record join mismatch")
        require(r["geometry_sha256"]==g[r["No"]]["geometry_sha256"],"Geometry hash mismatch")
        require(r["result_json"]==source[r["No"]]["result_json"],"Result provenance mismatch")
        row={k:r[k] for k in ["No","Profile","Series","Gridline","geometry_sha256"]}
        row.update(Image_CSV=int(r["Image_CSV"]),Image_TIFF=int(r["Image_TIFF"]),
                   Stage=int(r["Stage"]),day=int(r["day"]))
        require(DAYS[row["Stage"]]==row["day"],"Incorrect Stage-to-day mapping")
        for k in ["width_um","L_um","U_um","gap_pixels","numeric_half_gap_um"]:
            row[k]=float(r[k])
            require(math.isfinite(row[k]),"Nonfinite width")
        require(0<=row["L_um"]<=row["U_um"]+1e-8,"Invalid physical-unit bounds")
        require(row["gap_pixels"]<=.25+1e-8,"LC gap exceeds tolerance")
        require(np.isclose(row["width_um"],(row["L_um"]+row["U_um"])/2),"Width midpoint mismatch")
        require(np.isclose(row["U_um"]-row["L_um"],SCALE*row["gap_pixels"],atol=1e-8),"Unit mismatch")
        require(np.isclose(row["numeric_half_gap_um"],(row["U_um"]-row["L_um"])/2),"Half-gap mismatch")
        rows.append(row)
    require(len({(*key(r),r["Stage"]) for r in rows})==16010,"Duplicate longitudinal key")
    available=defaultdict(dict)
    for row in rows:available[key(row)][row["Stage"]]=row
    positions=defaultdict(set)
    for r in original:positions[key(r)].add(int(r["Stage"]))
    require(len(positions)==3183 and all(s==set(DAYS) for s in positions.values()),"Invalid original position roster")
    fixed={k:v for k,v in available.items() if set(v)==set(DAYS)}
    membership=[];long=[]
    for k in sorted(positions):
        records=available.get(k,{})
        complete=k in fixed
        baseline=records[1]["width_um"] if 1 in records else None
        positive=bool(complete and baseline>0)
        membership.append(dict(Series=k[0],Image_CSV=k[1],Gridline=k[2],
            valid_stages=len(records),F=complete,C=positive,C20=bool(positive and baseline>20),
            C50=bool(positive and baseline>50),baseline_um=baseline))
        if not complete:continue
        for stage in DAYS:
            row=dict(records[stage]);row.update(baseline_um=baseline,decrease_um=baseline-row["width_um"],
                CCR_percent=ccr(baseline,row["width_um"]),C=positive,
                C20=bool(positive and baseline>20),C50=bool(positive and baseline>50))
            require(row["CCR_percent"] is None or row["CCR_percent"]<=100+1e-8,"CCR exceeds physical nonnegative-width limit")
            row["CCR_bounds_available"]=bool(positive and (stage==1 or records[1]["L_um"]>0))
            if stage==1 and positive:
                row.update(CCR_lower=0.,CCR_upper=0.,CCR_numeric_span=0.)
            elif row["CCR_bounds_available"]:
                lower=100*(1-row["U_um"]/records[1]["L_um"])
                upper=100*(1-row["L_um"]/records[1]["U_um"])
                require(lower-1e-8<=row["CCR_percent"]<=upper+1e-8,"CCR estimate not within propagated bounds")
                row.update(CCR_lower=lower,CCR_upper=upper,CCR_numeric_span=upper-lower)
            else:row.update(CCR_lower=None,CCR_upper=None,CCR_numeric_span=None)
            long.append(row)
    return original,rows,fixed,membership,long

def analyze(original,available,fixed,membership,long,rq1,pairs):
    save("cohort_membership",membership);save("trajectories",long)
    cohorts=[]
    for s in SERIES:
        allpos=[r for r in membership if r["Series"]==s]
        f=[r for r in allpos if r["F"]];c=[r for r in allpos if r["C"]]
        allimages={r["Image_CSV"] for r in allpos};kept={r["Image_CSV"] for r in f}
        cohorts.append(dict(Series=s,original_positions=len(allpos),F=len(f),C=len(c),
            images_F=len(kept),images_C=len({r["Image_CSV"] for r in c}),
            retained_percent=100*len(f)/len(allpos),excluded_images=";".join(map(str,sorted(allimages-kept)))))
    save("cohorts",cohorts)

    summary=[]
    for s in SERIES:
        for cohort in ["F","C","C20","C50"]:
            for day in DAYS.values():
                h=[r for r in long if r["Series"]==s and r["day"]==day and (cohort=="F" or r[cohort])]
                if not h:continue
                for metric in ["width_um","decrease_um"]+([] if cohort=="F" else ["CCR_percent"]):
                    images=defaultdict(list)
                    for r in h:images[r["Image_CSV"]].append(r[metric])
                    for weight,values in [("Gridline",[r[metric] for r in h]),
                                          ("Image",[float(np.mean(v)) for v in images.values()])]:
                        summary.append(dict(Series=s,cohort=cohort,day=day,metric=metric,weight=weight,
                            n_positions=len(h),n_images=len(images),**stats(values)))
                # Independent aggregate identities for fixed temporal cohorts.
                require(np.isclose(np.mean([r["decrease_um"] for r in h]),
                                   np.mean([r["baseline_um"] for r in h])-np.mean([r["width_um"] for r in h])),
                        "Absolute decrease identity failed")
                if cohort!="F":
                    require(np.isclose(100*sum(r["decrease_um"] for r in h)/sum(r["baseline_um"] for r in h),
                        np.average([r["CCR_percent"] for r in h],weights=[r["baseline_um"] for r in h])),
                        "Weighted CCR identity failed")
    save("trajectory_summary",summary)
    save("day28_summary",[r for r in summary if r["day"]==28])
    intervals=[]
    for k,records in fixed.items():
        for a,b in zip(list(DAYS)[:-1],list(DAYS)[1:]):
            decrease=records[a]["width_um"]-records[b]["width_um"]
            intervals.append(dict(Series=k[0],Image_CSV=k[1],Gridline=k[2],
                start=DAYS[a],end=DAYS[b],decrease_um=decrease,
                decrease_per_day=decrease/(DAYS[b]-DAYS[a])))
    save("interval_records",intervals)
    interval_summary=[]
    for s in SERIES:
        for a,b in zip(list(DAYS.values())[:-1],list(DAYS.values())[1:]):
            h=[r for r in intervals if r["Series"]==s and r["start"]==a and r["end"]==b]
            for metric in ["decrease_um","decrease_per_day"]:
                for weight in ["Gridline","Image"]:
                    interval_summary.append(dict(Series=s,start=a,end=b,metric=metric,weight=weight,
                        n_positions=len(h),mean=weighted_mean(h,metric,weight),
                        increasing_positions=sum(r["decrease_um"]<0 for r in h)))
    save("interval_summary",interval_summary)

    loo=[]
    for s in SERIES:
        for metric in ["width_um","decrease_um","CCR_percent"]:
            h=[r for r in long if r["Series"]==s and (metric!="CCR_percent" or r["C"])]
            images=sorted({r["Image_CSV"] for r in h})
            require(len(images)>=2,"Not enough images for leave-one-image-out")
            for omitted in images:
                for day in DAYS.values():
                    rest=[r for r in h if r["day"]==day and r["Image_CSV"]!=omitted]
                    full=[r for r in h if r["day"]==day]
                    for weight in ["Gridline","Image"]:
                        value=weighted_mean(rest,metric,weight);reference=weighted_mean(full,metric,weight)
                        loo.append(dict(Series=s,omitted_image=omitted,day=day,metric=metric,
                            weight=weight,value=value,full=reference,shift=value-reference,n_positions=len(rest)))
    save("leave_image_out",loo)
    late=[]
    for s in SERIES:
        for weight in ["Gridline","Image"]:
            c=[r for r in long if r["Series"]==s and r["C"]]
            full=weighted_mean([r for r in c if r["day"]==28],"CCR_percent",weight)-weighted_mean(
                 [r for r in c if r["day"]==14],"CCR_percent",weight)
            changes=[]
            for image in sorted({r["Image_CSV"] for r in c}):
                byday={r["day"]:r["value"] for r in loo if r["Series"]==s and r["metric"]=="CCR_percent"
                       and r["weight"]==weight and r["omitted_image"]==image}
                changes.append(byday[28]-byday[14])
            signs={"positive" if x>1e-9 else "negative" if x< -1e-9 else "zero" for x in changes}
            late.append(dict(Series=s,weight=weight,full_change_pp=full,loo_min_pp=min(changes),
                loo_max_pp=max(changes),omissions=len(changes),
                omission_direction=next(iter(signs)) if len(signs)==1 else "mixed"))
    save("late_change",late)

    coverage=[]
    for s in SERIES:
        for stage,day in DAYS.items():
            allr=[r for r in original if r["Series"]==s and int(r["Stage"])==stage]
            valid=[r for r in available if r["Series"]==s and r["Stage"]==stage]
            retained=[r for r in long if r["Series"]==s and r["Stage"]==stage]
            counts=Counter(r["status"] for r in allr)
            coverage.append(dict(Series=s,Stage=stage,day=day,total=len(allr),
                valid_LC=len(valid),valid_percent=100*len(valid)/len(allr),fixed_F=len(retained),
                no_detection=counts["no_detection"],no_intersection=counts["no_intersection"],
                geometry_error=counts["geometry_error"],
                mean_available_LC_um=float(np.mean([r["width_um"] for r in valid])),
                mean_fixed_LC_um=float(np.mean([r["width_um"] for r in retained]))))
    save("coverage",coverage)
    save("rq1_pairs",pairs)
    save("rq1_overview",[rq1])
    bounds=[r["CCR_numeric_span"] for r in long if r["day"]==28 and r["C"]
            and r["CCR_numeric_span"] is not None]
    audit=dict(status="PASS",original_records=len(original),valid_LC_records=len(available),
        original_positions=len(membership),F=sum(r["F"] for r in membership),
        C=sum(r["C"] for r in membership),retained_position_percent=100*len(fixed)/len(membership),
        cohorts=cohorts,RQ1=rq1,day28_CCR_numeric_span=stats(bounds),
        day28_CCR_bounds_missing=sum(r["day"]==28 and r["C"] and not r["CCR_bounds_available"] for r in long),
        late_change=late,uses_MANwidth=False,algorithm_and_G_sensitivity_run=False,
        scope="Fixed six-stage LC cohort; descriptive series summaries and sensitivity. Missing mask/geometry is not imputed as zero. Numerical bounds are not confidence intervals.",
        source_files={str(p):sha(p) for p in [WIDTH/"results.csv",WIDTH/"record_sources.csv",
            GEO/"geometry.csv",RQ1/"pairs.csv",RQ1/"summary.json"]})
    return audit

def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    selfcheck()
    rq1,pairs=audit_rq1()
    print("RQ1 AUDIT PASS: 72 complete pairs; common tolerances and table counts agree",flush=True)
    original,available,fixed,membership,long=load_inputs()
    print("LC INPUT PASS:",len(available),"converged records",flush=True)
    print("COHORT F:",len(fixed),"| C:",sum(r["C"] for r in membership),flush=True)
    if args.check:
        print("CHECK COMPLETE. No analysis tables or figures written.",flush=True)
        return
    import plot_local_analysis
    code=[Path(__file__),Path(plot_local_analysis.__file__)]
    config=dict(input_sha256={str(p):sha(p) for p in [WIDTH/"results.csv",WIDTH/"record_sources.csv",
        GEO/"geometry.csv",RQ1/"pairs.csv",RQ1/"summary.json"]},
        code_sha256={str(p):sha(p) for p in code},
        versions={n:version(n) for n in ["numpy","matplotlib"]},
        cohorts="F: six converged stages; C: F and LC baseline>0; C20/C50: LC baseline>20/>50 um",
        weights="Equal Gridline weights or equal means of images containing retained positions",
        days=DAYS,uses_MANwidth=False)
    config=json.loads(json.dumps(config))
    if OUT.exists():
        require((OUT/"config.json").exists() and json.loads((OUT/"config.json").read_text(encoding="utf-8"))==config,
                "Analysis inputs/code changed; preserve the existing version and use a new output")
    else:
        OUT.mkdir(parents=True,exist_ok=False);dump_json(OUT/"config.json",config)
    (OUT/"tables").mkdir(exist_ok=True)
    audit=analyze(original,available,fixed,membership,long,rq1,pairs)
    plot_local_analysis.make_plots(OUT,SERIES)
    dump_json(OUT/"summary.json",audit)
    print(json.dumps({k:audit[k] for k in ["status","original_records","valid_LC_records","original_positions",
        "F","C","retained_position_percent","cohorts","day28_CCR_bounds_missing","uses_MANwidth"]},indent=2),flush=True)
    for r in read_csv(OUT/"tables/day28_summary.csv"):
        if r["weight"]=="Gridline" and r["metric"]=="CCR_percent" and r["cohort"] in ("C","C20","C50"):
            print(r["Series"],r["cohort"],r["n_positions"],r["mean"],r["median"])
    print("ANALYSIS COMPLETE:",OUT,flush=True)

if __name__=="__main__":main()