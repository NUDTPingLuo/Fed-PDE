"""Seven-task main-results plate. Run: python plot_fig3_training_v2.py"""
from pathlib import Path
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, Normalize, LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/fig3_training_v2"
TASK = {"antiderivative":"Antiderivative", "burgers":"Burgers", "diffusion_reaction":"Diffusion–reaction",
        "darcy":"Darcy", "shallow_water":"Shallow water", "cfd_cylinder":"Cylinder flow", "openfwi":"CurveFault-B"}
AL = [10, 1, .1, .01]
CON = ["iid"] + [f"alpha_{v:g}" for v in AL]
SEEDS = [0, 1, 42, 999, 2026]
BLUE, RUST, INK = "#0072B2", "#C55112", "#25343B"
MET = ["distance", "gradient", "iid_weight_divergence"]


def load():
    main = []
    rows, history = [], []
    for task in TASK:
        base = "formal" if task in list(TASK)[:3] else "public"
        p, = (ROOT/"results"/base/task).glob("*_alpha_seed_raw.csv")
        a = pd.read_csv(p)
        expected = {(s, v) for s in SEEDS for v in AL}
        assert len(a)==len(expected) and set(zip(a.seed, a.severity_value))==expected
        assert a.task.eq(task).all() and np.isfinite(a[MET]).all().all()
        main.append(a[["task","seed","severity_value",*MET]].copy())
        folder = ROOT/"results/best_val/main"/task
        for s in SEEDS:
            for cond in CON:
                d = json.loads((folder/f"seed_{s}"/cond/"result.json").read_text())
                hist = d["validation_history"]
                assert [v["round"] for v in hist] == list(range(20,1001,20))
                assert np.isfinite([v["val_relative_l2"] for v in hist]).all()
                assert (d["seed"],d["condition"],d["last_round"]) == (s,cond,1000)
                assert d["best_round"] == min(hist,key=lambda v:v["val_relative_l2"])["round"]
                rows.append((task,s,cond,d["best_round"],d["best_val_test_l2"],d["last_test_l2"]))
                if task in ("burgers","openfwi") and cond in ("iid",CON[-1]):
                    history.extend((task,s,cond,v["round"],v["val_relative_l2"]) for v in hist)
    run = pd.DataFrame(rows,columns=["task","seed","condition","selected","best","last"])
    assert np.isfinite(run[["last","best"]]).all().all()
    iid = run[run.condition=="iid"][["task","seed","best"]].rename(columns={"best":"iid_best"})
    run = run.merge(iid,on=["task","seed"],validate="many_to_one")
    run["excess_pp"] = 100*(run.best - run.iid_best)
    run["late_pp"] = 100*(run["last"] - run.best)
    return pd.concat(main),run,pd.DataFrame(history,columns=["task","seed","condition","round","val_l2"])


def plot():
    raw,run,hist = load()
    OUT.mkdir(parents=True,exist_ok=True)
    for name,df in [("original_protocol",raw),("validation_protocol",run),("validation_curves",hist)]:
        df.to_csv(OUT/f"{name}.csv",index=False)
    plt.style.use(ROOT/"tools/skills/fed-pde-figure-style/assets/fed-pde.mplstyle")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial"],
                         "pdf.fonttype":42,"svg.fonttype":"none","font.size":6.5})
    fig=plt.figure(figsize=(7.0866,6.2992))
    ax=fig.add_axes
    def text(x,y,msg,**kw):
        fig.text(x,y,msg,ha=kw.pop("ha","center"),va="center",**kw)
    def head(x,y,l,msg):
        text(x,y,l,ha="left",size=10,weight="bold")
        text(x+.026,y,msg,ha="left",size=8,weight="bold")
    def heat(a,values,norm,cmap,fmt,labels):
        im=a.imshow(values,aspect="auto",interpolation="nearest",norm=norm,cmap=cmap)
        for (r,c),v in np.ndenumerate(values):
            dark=np.dot(im.cmap(norm(v))[:3],[.213,.715,.072])<.51
            a.text(c,r,fmt(v),fontsize=5.7,color="white" if dark else INK,ha="center",va="center")
        a.set(xticks=range(4),xticklabels=[f"{v:g}" for v in AL],yticks=range(7),
              yticklabels=list(TASK.values()) if labels else [])
        a.tick_params(length=0,pad=2)
        for sp in a.spines.values(): sp.set_visible(False)
        return im
    def scale(im,x,w,ticks):
        cax=ax([x,.655,w,.009])
        cb=fig.colorbar(im,cax=cax,orientation="horizontal")
        cb.set_ticks(ticks,labels=[f"{v:g}".replace("-","−") for v in ticks])
        cb.ax.tick_params(length=1.6,pad=1,labelsize=5.4)
        cb.outline.set_visible(False)
    def rowaxis(a,names,labels=True):
        a.set(ylim=(len(names)-.45,-.55),yticks=range(len(names)),
              yticklabels=[TASK[k] for k in names] if labels else [])
        a.tick_params(axis="y",length=0,pad=3)
        a.spines["left"].set_visible(False)
        a.axvline(0,color="#949FA3",ls=":",lw=.75,zorder=0)
    head(.012,.973,"a","Partition and model geometry")
    head(.635,.973,"b","Validation-selected test error")
    text(.319,.942,"Original benchmark",size=6.3,color="#52646B")
    text(.810,.942,"Independent validation protocol",size=6.3,color="#52646B")
    titles=["Solution distance","Initial gradient\ndisagreement","Final parameter\ndeviation"]
    seq=LinearSegmentedColormap.from_list("petrol",["#F1F6F5","#A8D4CC","#4D9999","#195363"])
    top=[]
    for j,(metric,maxval) in enumerate(zip(MET,[2,1,1.5])):
        x=.132+j*.158; w=.143
        a=ax([x,.710,w,.168]);top.append(a)
        vals=raw.pivot_table(index="task",columns="severity_value",values=metric).loc[list(TASK),AL]
        im=heat(a,vals.to_numpy(),Normalize(0,maxval),seq,lambda v:f"{v:.2f}" if v>=.01 else f"{v:.3f}",j==0)
        text(x+w/2,.908,titles[j],size=6.4)
        scale(im,x+.014,w-.028,[0,maxval/2,maxval])
    iidmean=100*run[run.condition=="iid"].groupby("task").best.mean().loc[list(TASK)]
    baseline=ax([.648,.710,.062,.168]);baseline.set(xlim=(0,1),ylim=(6.5,-.5));baseline.axis("off")
    for i,v in enumerate(iidmean): baseline.text(.5,i,f"{v:.3f}" if v<1 else f"{v:.2f}",ha="center",va="center",size=6.2)
    text(.679,.908,"IID\nerror (%)",size=6.4)
    b=ax([.733,.710,.246,.168])
    vals=run.pivot_table(index="task",columns="condition",values="excess_pp").loc[list(TASK),CON[1:]]
    limit=np.ceil(abs(vals.to_numpy()).max())
    im=heat(b,vals.to_numpy(),AsinhNorm(linear_width=.16,vmin=-limit,vmax=limit),"RdBu_r",
            lambda v:f"{v:.3f}" if abs(v)<.02 else f"{v:.2f}",False)
    text(.856,.908,"Non-IID − IID (pp)",size=6.4)
    scale(im,.765,.18,[-limit,-1,0,1,limit])
    text(.32,.613,"Columns: Dirichlet concentration α",size=6.1)
    text(.855,.613,"Columns: α",size=6.1)

    head(.012,.570,"c","Seed-to-seed variation at α = 0.01")
    text(.705,.570,"Seed",ha="left",size=6.2)
    text(.815,.570,"Mean and 95% CI",ha="left",size=6.2)
    fig.add_artist(Line2D([.69],[.570],marker="o",markersize=3,mfc="#88B9D2",mec="none",transform=fig.transFigure))
    fig.add_artist(Line2D([.772,.805],[.570,.570],color=BLUE,marker="D",markevery=[],lw=1,transform=fig.transFigure))
    fig.add_artist(Line2D([.788],[.570],marker="D",markersize=3,color=BLUE,transform=fig.transFigure))
    focus=run[run.condition==CON[-1]]
    cs=[]
    for j,keys in enumerate([list(TASK),[k for k in TASK if k!="darcy"]]):
        x,w=[(.132,.353),(.633,.346)][j]
        a=ax([x,.344,w,.165]);cs.append(a);rowaxis(a,keys)
        for i,k in enumerate(keys):
            v=focus[focus.task==k].sort_values("seed").excess_pp.to_numpy()
            a.scatter(v,i+np.linspace(-.23,.23,len(v)),s=8,c="#88B9D2",edgecolors="none",zorder=2)
            a.errorbar(v.mean(),i,xerr=t.ppf(.975,4)*v.std(ddof=1)/np.sqrt(5),
                       fmt="D",ms=3,lw=.9,capsize=2,color=BLUE,zorder=3)
        a.set_title(["All seven tasks","Six tasks on an expanded scale"][j],size=6.7)
        a.set_xlabel("Non-IID − IID test error (pp)",labelpad=2)
        a.tick_params(axis="x",length=2,pad=2)
    head(.012,.254,"d","From the selected checkpoint to round 1,000")
    colors=["#525F69",RUST];marks=["o","D"]
    handles=[Line2D([],[],color=color,marker=m,ms=3,ls=ls,label=lab) for color,m,ls,lab in
             zip(colors,marks,["--","-"],["Stratified IID","α = 0.01"])]
    fig.legend(handles=handles,loc="center right",bbox_to_anchor=(.983,.254),ncol=2,fontsize=6.2,handlelength=1.8)
    bounds=[(.132,.278),(.495,.204),(.775,.204)]
    ds=[ax([x,.064,w,.139]) for x,w in bounds]
    a=ds[0];rowaxis(a,list(TASK))
    for i,k in enumerate(TASK):
        vals=[run[(run.task==k)&(run.condition==cond)].late_pp.mean() for cond in [CON[0],CON[-1]]]
        a.plot(vals,[i-.14,i+.14],color="#A8B3B8",lw=.75)
        for j,v in enumerate(vals):
            a.plot(v,i+[-.14,.14][j],marker=marks[j],ms=3.3,color=colors[j],mfc=["white",RUST][j])
    a.set_title("Change in test error",size=6.6)
    a.set_xlabel("Last − selected (pp)",labelpad=2)
    a.tick_params(axis="x",length=2,pad=2)
    for a,k in zip(ds[1:],["openfwi","burgers"]):
        for j,cond in enumerate(["iid",CON[-1]]):
            p=hist[(hist.task==k)&(hist.condition==cond)].pivot(index="round",columns="seed",values="val_l2")
            y=p.mean(axis=1); lo,hi=p.min(axis=1),p.max(axis=1)
            a.fill_between(p.index,lo,hi,color=colors[j],alpha=.095,linewidth=0)
            a.plot(p.index,y,color=colors[j],ls=["--","-"][j],lw=1)
        a.set_title(TASK[k],size=6.6)
        a.set(xlim=(0,1000),xticks=[20,500,1000],xlabel="Round")
        a.tick_params(length=2,pad=2)
        if k=="openfwi": a.set_ylabel("Validation relative L₂",labelpad=2)
    fig.canvas.draw()
    scripts=Path(os.getenv("NATURE_FIGURE_SCRIPTS",Path.home()/".codex/skills/nature-figure/scripts"))
    if scripts.is_dir():
        sys.path.insert(0,str(scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,axes=top+cs+ds[1:],panel_ids=list("ABCDEFG"),
            row_groups=[list("ABC"),list("DE"),list("FG")],strict=True,json_out=OUT/"alignment.json")
    fig.savefig(OUT/"fig3_training_v2.pdf",dpi=400)
    fig.savefig(OUT/"fig3_training_v2.svg",dpi=400)
    fig.savefig(OUT/"fig3_training_v2.png",dpi=400)
    from PIL import Image
    with Image.open(OUT/"fig3_training_v2.png") as im:
        im.thumbnail((1350,1350))
        im.save(OUT/"preview.png")
    plt.close(fig)


if __name__=="__main__":
    plot()
