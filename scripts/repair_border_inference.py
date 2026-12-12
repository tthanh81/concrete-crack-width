"""Complete only the missing edge records, preserving the original run.
Original full-run files and configuration are read-only in this script.
"""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
from importlib.metadata import version
import argparse,csv,hashlib,json,os,shutil,time,traceback
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
import run_full_inference as base
from inference_core import infer

ROOT=base.ROOT
PARENT=ROOT/"outputs/full_inference_cpu_v1"
MANIFEST=ROOT/"outputs/full_manifest/jobs.csv"
OUT=ROOT/"outputs/border_repair_cpu_v1"

def clamped_box(j,size):
    w,h=size
    base.require(w>=640 and h>=640,"TIFF smaller than 640 pixels")
    old=base.crop_box(j)
    x=max(0,min(old[0],w-640))
    y=max(0,min(old[1],h-640))
    return (x,y,x+640,y+640),old

def flags(j,size):
    w,h=size
    return any(not (0<=float(j[k+"_x"])<w and 0<=float(j[k+"_y"])<h)
               for k in ("A","B"))

def patch_from_page(im,j):
    box,old=clamped_box(j,im.size)
    patch=np.array(im.crop(box).convert("RGB"),dtype=np.uint8)
    base.require(patch.shape==(640,640,3),"Invalid shifted patch")
    return patch,np.array(box[:2],dtype=np.int64),old

def save_csv(path,rows,fields):
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    os.replace(temp,path)

def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((PARENT/"run_config.json").read_text(encoding="utf-8"))
    parent_sha=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    base.require(parent_sha==json.loads((PARENT/"summary.json").read_text())["run_config_sha256"],
                 "Unexpected parent run configuration")
    base.require(base.sha(MANIFEST)==cfg["manifest_sha256"],"Manifest changed")
    base.require(base.sha(base.MODEL)==cfg["checkpoint_sha256"],"Checkpoint changed")
    for name,digest in cfg["code_sha256"].items():
        base.require(base.sha(Path(__file__).with_name(name))==digest,
                     "Original inference code changed: "+name)
    for name,expected in cfg["versions"].items():
        base.require(version(name)==expected,"Environment changed: "+name)
    base.require(torch.get_num_threads()==cfg["torch_threads"],"Torch thread count changed")
    jobs=base.read_jobs(MANIFEST)
    sizes={}
    for path,expected in cfg["source_fingerprints"].items():
        st=Path(path).stat()
        base.require(dict(size_bytes=st.st_size,mtime_ns=st.st_mtime_ns)==expected,
                     "Source TIFF changed: "+path)
        with Image.open(path) as im:
            base.require(im.n_frames==6,"TIFF does not have six frames: "+path)
            sizes[path]=im.size
    plan=[];existing=[]
    for j in jobs:
        box,old=clamped_box(j,sizes[j["tif_path"]])
        f=PARENT/"records"/base.record_name(j)
        shifted=box!=old
        if f.exists():
            base.require(not shifted,"An edge record already exists in parent run; inspect it first")
            existing.append((j,f))
        else:
            base.require(shifted,"Missing record is not an edge-crop case: "+j["Profile"])
            plan.append(j)
    base.require(len(existing)==18474 and len(plan)==624,
                 f"Unexpected record counts: parent={len(existing)}, repair={len(plan)}")
    print("PLAN PASS: 18474 parent records preserved; 624 missing edge records",flush=True)
    print("ROI endpoint outside source:",sum(flags(j,sizes[j["tif_path"]]) for j in plan),
          "records; preserve original endpoints and flag for geometry review",flush=True)
    repair_cfg=dict(schema="border_repair_shift640_v1",parent_config_sha256=parent_sha,
        manifest_sha256=cfg["manifest_sha256"],checkpoint_sha256=cfg["checkpoint_sha256"],
        inference_code_sha256=cfg["code_sha256"],versions=cfg["versions"],
        repair_code_sha256=base.sha(__file__),
        crop_rule="640-square origin clamped inside original TIFF; retain original global ROI endpoints",
        expected_repair=624,expected_parent=18474,pixel_size_um=3.96875,
        device="cpu",source_fingerprints=cfg["source_fingerprints"])
    repair_sha=hashlib.sha256(json.dumps(repair_cfg,sort_keys=True).encode()).hexdigest()
    if OUT.exists():
        oldcfg=OUT/"run_config.json"
        base.require(oldcfg.exists() and json.loads(oldcfg.read_text(encoding="utf-8"))==repair_cfg,
                     "Repair inputs/code changed; preserve this directory and use another output path")
    else:
        OUT.mkdir(parents=True,exist_ok=False)
        base.atomic_json(OUT/"run_config.json",repair_cfg)
    records=OUT/"records";records.mkdir(exist_ok=True)
    rows=[]
    for j in plan:
        box,old=clamped_box(j,sizes[j["tif_path"]])
        rows.append(dict(Profile=j["Profile"],Series=j["Series"],Image_TIFF=j["Image_TIFF"],
            Image_CSV=j["Image_CSV"],Gridline=j["Gridline"],Stage=j["Stage"],
            original_x=old[0],original_y=old[1],actual_x=box[0],actual_y=box[1],
            shift_x=box[0]-old[0],shift_y=box[1]-old[1],
            roi_partially_outside_source=flags(j,sizes[j["tif_path"]])))
    save_csv(OUT/"repair_plan.csv",rows,list(rows[0]))
    if args.check_only:
        # Meaningful regression: all original successful crops stay identical
        # under the new rule; all planned crops fit within real source pixels.
        for j,f in existing:
            box,old=clamped_box(j,sizes[j["tif_path"]])
            base.require(box==old,"Interior crop changed")
        for j in plan:
            box,_=clamped_box(j,sizes[j["tif_path"]])
            w,h=sizes[j["tif_path"]]
            base.require(0<=box[0] and 0<=box[1] and box[2]<=w and box[3]<=h,"Invalid repair crop")
            # The surveyed grid point must remain visible, including points on the image boundary.
            base.require(box[0]<=float(j["p_x"])<box[2] and box[1]<=float(j["p_y"])<box[3],
                         "Survey point not in repair patch")
        base.atomic_json(OUT/"preflight.json",dict(parent_records=18474,repair_records=624,
            interior_crop_unchanged=True,all_repair_crops_in_bounds=True,
            original_ROI_coordinates_preserved=True,repair_config_sha256=repair_sha))
        print("CHECK PASS: interior crops unchanged; 624 shifted crops fit the TIFFs",flush=True)
        print("OUTPUT:",OUT,flush=True)
        print("Repair inference has NOT started.",flush=True)
        return

    print("Validating saved parent results (reading only)...",flush=True)
    dataset=[];counts=Counter()
    for n,(j,f) in enumerate(existing,1):
        status=base.validate_existing(f,j,parent_sha)
        counts[status]+=1
        dataset.append(dict(No=j["No"],Profile=j["Profile"],Series=j["Series"],
            Image_CSV=j["Image_CSV"],Image_TIFF=j["Image_TIFF"],Gridline=j["Gridline"],
            Stage=j["Stage"],day=j["day"],npz_path=str(f),
            inference_status=status,run_config_sha256=parent_sha,
            crop_policy="original_centered_in_bounds",roi_partially_outside_source=False))
        if n%2000==0 or n==len(existing):print(f"PARENT VALID {n}/18474",flush=True)
    pending=[];repair_status={}
    for j in plan:
        f=records/base.record_name(j)
        if f.exists():repair_status[j["Profile"]]=base.validate_existing(f,j,repair_sha)
        else:pending.append(j)
    base.require(shutil.disk_usage(OUT).free>3*2**30,"Less than 3 GiB free")
    batches=defaultdict(list)
    for j in pending:batches[j["tif_path"]].append(j)
    model=YOLO(str(base.MODEL)) if pending else None
    start=time.perf_counter();failed=0
    with (OUT/"events.jsonl").open("a",encoding="utf-8",buffering=1) as events:
        def log(data):
            data["utc"]=datetime.now(timezone.utc).isoformat()
            events.write(json.dumps(data,ensure_ascii=False)+"\n")
        for path,group in sorted(batches.items()):
            stages=defaultdict(list)
            for j in group:stages[int(j["Stage"])].append(j)
            print("REPAIR TIFF:",Path(path).name,"| pending:",len(group),flush=True)
            with Image.open(path) as im:
                for stage,group_stage in sorted(stages.items()):
                    im.seek(stage-1)
                    for j in group_stage:
                        f=records/base.record_name(j)
                        try:
                            tick=time.perf_counter()
                            patch,origin,old=patch_from_page(im,j)
                            instance,merged,mask=infer(model,patch)
                            n=len(instance);status="detected" if n else "no_detection"
                            a=np.array([float(j["A_x"]),float(j["A_y"])])
                            b=np.array([float(j["B_x"]),float(j["B_y"])])
                            p=np.array([float(j["p_x"]),float(j["p_y"])])
                            payload=dict(merged_logits=merged,mask=mask,A_loc=a-origin,
                                B_loc=b-origin,p_grid_loc=p-origin,crop_origin_xy=origin,
                                requested_crop_origin_xy=np.array(old[:2],dtype=np.int64),
                                crop_shift_xy=origin-np.array(old[:2],dtype=np.int64),
                                roi_partially_outside_source=flags(j,im.size),
                                series=j["Series"],tif_name=Path(path).stem,roi_id=j["Gridline"],
                                stage=stage,day=int(j["day"]),Image_TIFF=int(j["Image_TIFF"]),
                                Image_CSV=int(j["Image_CSV"]),pixel_size_um=3.96875,color_space="RGB",
                                No=int(j["No"]),Profile=j["Profile"],detection_count=n,
                                inference_status=status,checkpoint_sha256=cfg["checkpoint_sha256"],
                                run_config_sha256=repair_sha,inference_input=cfg["input"],
                                confidence_threshold=0.25,iou_threshold=0.7,logit_threshold=0.0,
                                patch_sha256=hashlib.sha256(patch.tobytes()).hexdigest(),
                                patch_source=path,tiff_page_index=stage-1,
                                payload_schema="border_repair_shift640_v1")
                            temp=f.with_suffix(".npz.tmp")
                            with temp.open("wb") as stream:np.savez_compressed(stream,**payload)
                            os.replace(temp,f)
                            repair_status[j["Profile"]]=status
                            log(dict(Profile=j["Profile"],status=status,file=f.name,
                                     mask_pixels=int(mask.sum()),seconds=time.perf_counter()-tick))
                            if len(repair_status)%25==0 or len(repair_status)==624:
                                print(f"REPAIRED {len(repair_status)}/624 | errors={failed}",flush=True)
                            if shutil.disk_usage(OUT).free<2*2**30:raise OSError("Disk below 2 GiB free")
                        except OSError:raise
                        except Exception as e:
                            failed+=1
                            log(dict(Profile=j["Profile"],status="error",error=repr(e),
                                     traceback=traceback.format_exc()))
                            print("REPAIR ERROR:",j["Profile"],repr(e),flush=True)
    for j in plan:
        if j["Profile"] not in repair_status:continue
        f=records/base.record_name(j)
        status=base.validate_existing(f,j,repair_sha)
        counts[status]+=1
        dataset.append(dict(No=j["No"],Profile=j["Profile"],Series=j["Series"],
            Image_CSV=j["Image_CSV"],Image_TIFF=j["Image_TIFF"],Gridline=j["Gridline"],
            Stage=j["Stage"],day=j["day"],npz_path=str(f),inference_status=status,
            run_config_sha256=repair_sha,crop_policy="shifted_inside_source",
            roi_partially_outside_source=flags(j,sizes[j["tif_path"]])))
    dataset.sort(key=lambda j:int(j["No"]))
    save_csv(OUT/"dataset_records.csv",dataset,list(dataset[0]))
    summary=dict(expected_records=19098,parent_records=len(existing),
        repaired_records=len(repair_status),completed=len(dataset),pending=19098-len(dataset),
        detected=counts["detected"],no_detection=counts["no_detection"],
        flagged_partial_ROI_records=sum(flags(j,sizes[j["tif_path"]]) for j in plan),
        errors_this_attempt=failed,seconds_this_attempt=time.perf_counter()-start,
        dataset_manifest=str(OUT/"dataset_records.csv"),parent_config_sha256=parent_sha,
        repair_config_sha256=repair_sha)
    base.atomic_json(OUT/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    base.require(summary["pending"]==0,"Repair incomplete; inspect repair events.jsonl")
    base.require(len({j["Profile"] for j in dataset})==19098,"Duplicate dataset profiles")
    print("COMPLETE: all 19098 records indexed; parent results unchanged.",flush=True)
    print("Use dataset_records.csv for the subsequent geometric pipeline.",flush=True)

if __name__=="__main__":main()
