"""Figures from the descriptive CSV outputs; no model inference or width solving."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def label(s):
    return s.replace("CMd_","").replace("mths"," tháng").replace("_"," - ").replace(".",",")

def make_plots(root,series):
    output=root/"figures";output.mkdir(exist_ok=True)
    tables=root/"tables"
    summary=read(tables/"trajectory_summary.csv")
    trajectories=read(tables/"trajectories.csv")
    colors=["#0072B2","#009E73","#D55E00","#8C56A2"]
    days=[0,2,4,7,14,28]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
        "axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":True,"grid.alpha":.18,"pdf.fonttype":42})
    def save(name,fig):
        fig.savefig(output/(name+".png"),dpi=180,bbox_inches="tight")
        fig.savefig(output/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
    def get(s,cohort,metric,weight):
        return sorted([r for r in summary if r["Series"]==s and r["cohort"]==cohort
            and r["metric"]==metric and r["weight"]==weight],key=lambda r:int(r["day"]))
    for metric,name,ylabel,cohort in [
        ("width_um","rq2_width","Độ rộng LC (µm)","F"),
        ("decrease_um","rq2_decrease","Giảm so với ngày 0 (µm)","F"),
        ("CCR_percent","rq2_ccr","CCR (%)","C")]:
        fig,ax=plt.subplots(figsize=(8.5,4.5),layout="constrained")
        for s,color in zip(series,colors):
            rows=get(s,cohort,metric,"Gridline")
            ax.plot([int(r["day"]) for r in rows],[float(r["mean"]) for r in rows],
                    "o-",color=color,label=label(s))
        ax.set(xlabel="Thời gian (ngày)",ylabel=ylabel,xticks=days)
        ax.legend(ncol=2,fontsize=9)
        save(name,fig)
    fig,axs=plt.subplots(2,2,figsize=(10,6.5),layout="constrained")
    for ax,s,color in zip(axs.flat,series,colors):
        for weight,style in [("Gridline","-"),("Image","--")]:
            rows=get(s,"C","CCR_percent",weight)
            ax.plot([int(r["day"]) for r in rows],[float(r["mean"]) for r in rows],
                    "o"+style,color=color,label=weight)
        ax.set(title=label(s),xlabel="Ngày",ylabel="CCR (%)",xticks=days)
        ax.legend(fontsize=9)
    save("rq3_weighting",fig)

    fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    day28=[r for r in trajectories if int(r["day"])==28]
    for ax,metric,title in zip(axs,["baseline_um","CCR_percent"],
        ["Độ rộng ban đầu trên F (µm)","CCR ngày 28 trên C (%)"]):
        data=[]
        for s in series:
            data.append([float(r[metric]) for r in day28 if r["Series"]==s and
                         (metric!="CCR_percent" or r["C"]=="True")])
        ax.boxplot(data,whis=(5,95),showfliers=True,
                   tick_labels=["0,23 / 2","0,23 / 20","0,28 / 2","0,28 / 20"],
                   flierprops={"markersize":2,"alpha":.4})
        ax.set(title=title,xlabel="W/B / tuổi bê tông (tháng)")
        if metric=="CCR_percent":ax.set_yscale("symlog",linthresh=10)
    save("rq2_distributions",fig)

    fig,axs=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for ax,s,color in zip(axs.flat,series,colors):
        values=[];counts=[]
        for cohort in ["C","C20","C50"]:
            rows=[r for r in get(s,cohort,"CCR_percent","Gridline") if int(r["day"])==28]
            values.append(float(rows[0]["mean"]) if rows else np.nan)
            counts.append(int(rows[0]["n_positions"]) if rows else 0)
        ax.plot([0,1,2],values,"o-",color=color)
        ax.set(title=label(s),ylabel="CCR ngày 28 (%)",
               xticks=[0,1,2],xticklabels=[">0\nn="+str(counts[0]),
               ">20\nn="+str(counts[1]),">50\nn="+str(counts[2])],
               xlabel="Ngưỡng độ rộng LC ban đầu (µm)")
    save("rq3_thresholds",fig)

    late=read(tables/"late_change.csv")
    fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained")
    for weight,offset,color in [("Gridline",-.12,"#0072B2"),("Image",.12,"#D55E00")]:
        for i,s in enumerate(series):
            row=next(r for r in late if r["Series"]==s and r["weight"]==weight)
            full=float(row["full_change_pp"]);low=float(row["loo_min_pp"]);high=float(row["loo_max_pp"])
            ax.errorbar(full,i+offset,xerr=np.array([[max(0,full-low)],[max(0,high-full)]]),
                        fmt="o",capsize=4,color=color,label=weight if i==0 else None)
    ax.axvline(0,color="0.4",ls="--",lw=1)
    ax.set(yticks=list(range(4)),yticklabels=[label(s) for s in series],
           xlabel="Thay đổi CCR ngày 14-28 (điểm phần trăm)")
    ax.set_title("Điểm: toàn bộ ảnh; đoạn: khoảng qua các lần bỏ một ảnh")
    ax.legend()
    save("rq3_leave_image_out",fig)

    intervals=read(tables/"interval_summary.csv")
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,metric,ylabel in zip(axs,["decrease_um","decrease_per_day"],
                               ["Giảm độ rộng (µm)","Giảm trung bình mỗi ngày (µm/ngày)"]):
        for s,color in zip(series,colors):
            rows=sorted([r for r in intervals if r["Series"]==s and r["metric"]==metric
                         and r["weight"]=="Gridline"],key=lambda r:int(r["start"]))
            ax.plot(range(5),[float(r["mean"]) for r in rows],"o-",color=color,label=label(s))
        ax.axhline(0,color="0.4",lw=.7)
        ax.set(xticks=list(range(5)),xticklabels=["0-2","2-4","4-7","7-14","14-28"],
               xlabel="Khoảng thời gian (ngày)",ylabel=ylabel)
    axs[0].legend(fontsize=8)
    save("rq2_intervals",fig)

    coverage=read(tables/"coverage.csv")
    fig,ax=plt.subplots(figsize=(8.5,4.5),layout="constrained")
    for s,color in zip(series,colors):
        rows=sorted([r for r in coverage if r["Series"]==s],key=lambda r:int(r["day"]))
        ax.plot([int(r["day"]) for r in rows],[float(r["valid_percent"]) for r in rows],
                "o-",color=color,label=label(s))
    ax.set(xlabel="Thời gian (ngày)",ylabel="Bản ghi có độ rộng LC hợp lệ (%)",xticks=days,ylim=(0,105))
    ax.legend(ncol=2,fontsize=9)
    save("coverage",fig)

    pairs=read(tables/"rq1_pairs.csv")
    fig,axs=plt.subplots(1,3,figsize=(13,4.2),layout="constrained")
    for ax,left,right,title in zip(axs,["calls_L","chords_L","seconds_L"],
                                   ["calls_LC","chords_LC","seconds_LC"],
                                   ["Số lần gọi Alg1","Số lần tính dây","Thời gian (giây)"]):
        x=np.array([float(r[left]) for r in pairs]);y=np.array([float(r[right]) for r in pairs])
        lo=min(x.min(),y.min())*.8;hi=max(x.max(),y.max())*1.25
        ax.scatter(x,y,s=20,alpha=.75,color="#0072B2")
        ax.plot([lo,hi],[lo,hi],"--",color="0.5",lw=1)
        ax.set(xscale="log",yscale="log",xlim=(lo,hi),ylim=(lo,hi),
               xlabel="L",ylabel="LC",title=title)
    save("rq1_paired",fig)
    print("FIGURES:",output,flush=True)
