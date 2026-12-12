"""Stream fresh inference over the verified full manifest on this computer.
Run --check-only before --run. Interrupt with Ctrl+C; repeat the same --run
command to validate and skip completed NPZ records. No width is calculated.
"""
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
from importlib.metadata import version
import argparse, csv, hashlib, io, json, os, shutil, sys, time, traceback
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from inference_core import infer

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/"models/crack_yolo26_finetuned_best.pt"
PILOT=ROOT/"inputs/checks"
MODEL_SHA="7512211c5408185e18e7d130e0760770f7117d7bcd69e3c3819aad0e93eeb9ee"
Image.MAX_IMAGE_PIXELS=None  # Known local research TIFFs; process one page at a time.

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def require(ok,message):
    if not ok:
        raise ValueError(message)

def atomic_json(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    os.replace(temp,path)

def record_name(j):
    return f'{j["Series"]}_TIFF{j["Image_TIFF"]}_{j["Gridline"]}_Stage{j["Stage"]}.npz'

def crop_box(j):
    cx=int(round(float(j["p_x"])))
    cy=int(round(float(j["p_y"])))
    return (cx-320,cy-320,cx+320,cy+320)

def make_patch(im,j):
    box=crop_box(j)
    require(box[0]>=0 and box[1]>=0 and box[2]<=im.width and box[3]<=im.height,
            f"Crop extends outside TIFF: {record_name(j)}; {box}; size={im.size}")
    patch=np.array(im.crop(box).convert("RGB"),dtype=np.uint8)
    require(patch.shape==(640,640,3),"Invalid patch shape")
    return patch,np.array(box[:2],dtype=np.int64)

def read_jobs(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        jobs=list(csv.DictReader(f))
    require(len(jobs)==19098,"Manifest must contain 19098 records")
    keys={(j["Series"],int(j["Image_TIFF"]),j["Gridline"],int(j["Stage"])) for j in jobs}
    require(len(keys)==len(jobs),"Duplicate manifest keys")
    require(len({j["Profile"] for j in jobs})==len(jobs),"Duplicate Profile")
    return jobs

def verify_pilot(model,jobs):
    lookup={(j["Series"],int(j["Image_TIFF"]),j["Gridline"],int(j["Stage"])):j for j in jobs}
    files=sorted(PILOT.glob("*.npz"))
    require(len(files)==18,"Need all 18 reference pilot records")
    samples=[]
    start=time.perf_counter()
    for file in files:
        with np.load(file,allow_pickle=False) as z:
            key=(str(z["series"].item()),int(z["Image_TIFF"]),str(z["roi_id"].item()),int(z["stage"]))
            j=lookup[key]
            # Re-read the original TIFF so page index, crop and RGB conversion
            # are checked together, rather than just reusing saved patch pixels.
            with Image.open(j["tif_path"]) as im:
                require(im.n_frames==6,"TIFF does not have six frames")
                im.seek(int(j["Stage"])-1)
                patch,origin=make_patch(im,j)
            require(hashlib.sha256(patch.tobytes()).hexdigest()==z["patch_sha"].item(),f"Source patch mismatch: {file.name}")
            require(np.array_equal(origin,z["crop_origin_xy"]),f"Crop origin mismatch: {file.name}")
            instance,merged,mask=infer(model,patch)
            require(hashlib.sha256(instance.tobytes()).hexdigest()==z["instance_logits_sha"].item(),f"Instance logits mismatch: {file.name}")
            require(hashlib.sha256(merged.tobytes()).hexdigest()==z["merged_logits_sha"].item(),f"Merged logits mismatch: {file.name}")
            require(hashlib.sha256(mask.tobytes()).hexdigest()==z["mask_sha"].item(),f"Binary mask mismatch: {file.name}")
            buffer=io.BytesIO()
            np.savez_compressed(buffer,merged_logits=merged,mask=mask)
            samples.append(len(buffer.getvalue()))
        print(f"PILOT PASS {len(samples)}/18 | {file.name}",flush=True)
    return dict(checked=18,source_patch_equal=True,logits_equal=True,mask_equal=True,
                equality="bit-for-bit",seconds=time.perf_counter()-start,
                projected_payload_GiB=float(np.mean(samples)*len(jobs)/2**30))

def validate_existing(file,j,config_sha):
    with np.load(file,allow_pickle=False) as z:
        require(z["run_config_sha256"].item()==config_sha,f"Config mismatch: {file.name}")
        require(z["Profile"].item()==j["Profile"],f"Profile mismatch: {file.name}")
        require(z["merged_logits"].shape==(640,640),"Invalid stored logits")
        require(z["mask"].shape==(640,640),"Invalid stored mask")
        require(np.isfinite(z["merged_logits"]).all(),"Nonfinite stored logits")
        require(np.array_equal(z["mask"],z["merged_logits"]>0),"Inconsistent stored mask")
        status=str(z["inference_status"].item())
        require(status in ("detected","no_detection"),"Invalid completion status")
        return status

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=ap.parse_args()
    jobs=read_jobs(args.manifest)
    require(sha(MODEL)==MODEL_SHA,"Checkpoint hash differs from the verified pilot")
    # No inference or raw-image checks are repeated once a matching check receipt exists.
    source_fingerprints={}
    for p in sorted({j["tif_path"] for j in jobs}):
        st=Path(p).stat()
        source_fingerprints[p]=dict(size_bytes=st.st_size,mtime_ns=st.st_mtime_ns)
    config=dict(schema="merged_logits_rgb_source_v1",manifest_sha256=sha(args.manifest),
        checkpoint_sha256=MODEL_SHA,device="cpu",imgsz=640,conf=0.25,iou=0.7,
        logit_threshold=0.0,background_logit=-10.0,pixel_size_um=3.96875,
        input="BGR converted from original RGB crop",frame_rule="Stage minus 1",
        crop_rule="640 square around rounded ROI midpoint; out-of-image crops are errors",
        stores_patch=False,stores_instance_logits=False,stores_merged_logits=True,
        uses_MANwidth=False,torch_threads=torch.get_num_threads(),
        versions={n:version(n) for n in ["numpy","torch","torchvision","ultralytics","pillow"]},
        code_sha256={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name("inference_core.py")]},
        source_fingerprints=source_fingerprints)
    config_sha=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    output=args.output
    if output.exists():
        cfg=output/"run_config.json"
        require(cfg.is_file(),"Output directory exists without run_config.json; use a fresh path")
        require(json.loads(cfg.read_text(encoding="utf-8"))==config,
                "Existing run uses different inputs/code/configuration; choose a fresh output")
    else:
        output.mkdir(parents=True,exist_ok=False)
        atomic_json(output/"run_config.json",config)
    records=output/"records"
    records.mkdir(exist_ok=True)
    receipt=output/"pilot_replay.json"
    report=json.loads(receipt.read_text()) if receipt.exists() else None
    model=None
    if report is None or report.get("config_sha256")!=config_sha:
        model=YOLO(str(MODEL))
        report=verify_pilot(model,jobs)
        report["config_sha256"]=config_sha
        atomic_json(receipt,report)
    print("PILOT REPLAY: all 18 source patches, logits and masks match",flush=True)
    print("Estimated compressed logits/masks payload GiB:",round(report["projected_payload_GiB"],2),flush=True)
    print("Free disk GiB:",round(shutil.disk_usage(output).free/2**30,2),flush=True)
    print("OUTPUT:",output,flush=True)
    if args.check_only:
        print("CHECK COMPLETE. Full inference has NOT started.",flush=True)
        return
    expected={record_name(j) for j in jobs}
    unknown={p.name for p in records.glob("*.npz")}-expected
    require(not unknown,f"Unexpected files in records: {sorted(unknown)[:3]}")
    done=Counter()
    pending=[]
    print("Validating existing checkpoints...",flush=True)
    for j in jobs:
        f=records/record_name(j)
        if f.exists():
            # A corrupt record causes a visible stop; it is never silently accepted.
            done[validate_existing(f,j,config_sha)]+=1
        else:
            pending.append(j)
    remaining=len(pending)
    estimate=report["projected_payload_GiB"]*(remaining/len(jobs))*1.5+5
    require(shutil.disk_usage(output).free/2**30>=estimate,
            f"Insufficient free space: estimate with reserve is {estimate:.1f} GiB")
    if model is None and pending:
        model=YOLO(str(MODEL))
    batches=defaultdict(list)
    for j in pending:
        batches[j["tif_path"]].append(j)
    total_done=sum(done.values())
    started=time.perf_counter()
    error_count=0
    with (output/"events.jsonl").open("a",encoding="utf-8",buffering=1) as events:
        def log(event):
            event["utc"]=datetime.now(timezone.utc).isoformat()
            events.write(json.dumps(event,ensure_ascii=False)+"\n")
        for path,group in sorted(batches.items()):
            stages=defaultdict(list)
            for j in group:stages[int(j["Stage"])].append(j)
            print("TIFF:",Path(path).name,"| pending:",len(group),flush=True)
            try:
                image=Image.open(path)
                require(image.n_frames==6,f"Expected six TIFF frames: {path}")
            except Exception as e:
                for j in group:
                    log(dict(Profile=j["Profile"],status="read_error",error=str(e)))
                error_count+=len(group)
                print("TIFF READ ERROR:",str(e),flush=True)
                continue
            with image:
                for stage,stage_jobs in sorted(stages.items()):
                    try:
                        image.seek(stage-1)
                    except Exception as e:
                        for j in stage_jobs:log(dict(Profile=j["Profile"],status="read_error",error=str(e)))
                        error_count+=len(stage_jobs)
                        continue
                    for j in stage_jobs:
                        f=records/record_name(j)
                        try:
                            tick=time.perf_counter()
                            patch,origin=make_patch(image,j)
                            instance,merged,mask=infer(model,patch)
                            n=len(instance);status="detected" if n else "no_detection"
                            ax=np.array([float(j["A_x"]),float(j["A_y"])])
                            bx=np.array([float(j["B_x"]),float(j["B_y"])])
                            px=np.array([float(j["p_x"]),float(j["p_y"])])
                            payload=dict(merged_logits=merged,mask=mask,
                                A_loc=ax-origin,B_loc=bx-origin,p_grid_loc=px-origin,
                                crop_origin_xy=origin,series=j["Series"],tif_name=Path(path).stem,
                                roi_id=j["Gridline"],stage=stage,day=int(j["day"]),
                                Image_TIFF=int(j["Image_TIFF"]),Image_CSV=int(j["Image_CSV"]),
                                pixel_size_um=3.96875,color_space="RGB",No=int(j["No"]),
                                Profile=j["Profile"],detection_count=n,inference_status=status,
                                checkpoint_sha256=MODEL_SHA,run_config_sha256=config_sha,
                                inference_input="BGR converted from saved RGB",confidence_threshold=0.25,
                                iou_threshold=0.7,logit_threshold=0.0,
                                patch_sha256=hashlib.sha256(patch.tobytes()).hexdigest(),
                                patch_source=str(path),tiff_page_index=stage-1,
                                payload_schema="merged_logits_rgb_source_v1")
                            temp=f.with_suffix(".npz.tmp")
                            with temp.open("wb") as stream:
                                np.savez_compressed(stream,**payload)
                            os.replace(temp,f)
                            done[status]+=1;total_done+=1
                            log(dict(Profile=j["Profile"],file=f.name,status=status,
                                     detections=n,mask_pixels=int(mask.sum()),seconds=time.perf_counter()-tick))
                            if total_done%25==0 or total_done==len(jobs):
                                elapsed=time.perf_counter()-started
                                print(f"DONE {total_done}/{len(jobs)} | detected={done['detected']} "
                                      f"| no_detection={done['no_detection']} | errors={error_count} "
                                      f"| elapsed_min={elapsed/60:.1f}",flush=True)
                            if shutil.disk_usage(output).free<3*2**30:
                                raise OSError("Stopping: free disk below 3 GiB")
                        except OSError:
                            raise
                        except Exception as e:
                            error_count+=1
                            log(dict(Profile=j["Profile"],file=f.name,status="error",
                                     error=repr(e),traceback=traceback.format_exc()))
                            print("RECORD ERROR:",j["Profile"],repr(e),flush=True)
    summary=dict(expected_records=len(jobs),completed=sum(done.values()),
        detected=done["detected"],no_detection=done["no_detection"],errors_this_attempt=error_count,
        pending=len(jobs)-sum(done.values()),seconds_this_attempt=time.perf_counter()-started,
        run_config_sha256=config_sha)
    atomic_json(output/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    if summary["pending"]==624 and summary["completed"]==18474:
        print("Proceed to repair_border_inference.py to verify and repair 624 edge crops")
        return
    require(summary["pending"]==0,"Run incomplete; inspect events.jsonl, then resume with the same command")
    print("FULL INFERENCE COMPLETE. Width calculation has NOT started.",flush=True)

if __name__=="__main__":
    main()
