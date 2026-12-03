"""Fig. 3 with all concentrations and seven paired-error facets."""
import os
import sys
from pathlib import Path

from plot_fig3_training_v2 import ROOT, TASK, CON, AL, SEEDS, MET, load
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

OUT = ROOT/"output/fig3_training_v5"
BAR_COLS = ["#BAE3C2","#A3C6AA","#8DA892","#768B7A"]
COLS = ["#597E9D","#639487","#997D99","#BC8059"]
MARKS = ["o","s","^","D"]


def main():
    raw,runs,_ = load()
    OUT.mkdir(exist_ok=True,parents=True)
    raw.to_csv(OUT/"geometry.csv",index=False)
    runs.to_csv(OUT/"checkpoints.csv",index=False)
    non=runs[runs.condition!="iid"]
    plt.style.use(ROOT/"tools/skills/fed-pde-figure-style/assets/fed-pde.mplstyle")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial"],
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    fig=plt.figure(figsize=(7.0866,5.05))
    ax=fig.add_axes
    def text(x,y,s,**kw):
        fig.text(x,y,s,ha=kw.pop("ha","center"),va="center",**kw)
    def panel_letter(x,y,letter):
        text(x,y,letter,ha="left",weight="bold",size=9)
    def rows(a,names):
        a.set(ylim=(6.5,-.5),yticks=range(7),yticklabels=list(TASK.values()) if names else [])
        a.tick_params(axis="y",length=0,pad=2)
        a.tick_params(axis="x",length=2,pad=2)
    def legend(handles,x,y):
        fig.legend(handles=handles,bbox_to_anchor=(x,y),loc="center",ncol=len(handles),
                   handlelength=1,fontsize=5.7,columnspacing=1,handletextpad=.35)
    panel_letter(.009,.898,"a")
    panel_letter(.489,.898,"b")
    legend([Patch(facecolor=c,label=f"α = {v:g}") for c,v in zip(BAR_COLS,AL)],.269,.898)
    aa=[]
    for j,(m,ttl) in enumerate(zip(MET,["Solution\ndistance","Initial gradient\ndisagreement","Final parameter\ndeviation"])):
        a=ax([.121+.110*j,.529,.101,.300]); aa.append(a);rows(a,j==0)
        for z,(v,col) in enumerate(zip(AL,BAR_COLS)):
            vs=raw[raw.severity_value==v].groupby("task")[m].mean().loc[list(TASK)]
            a.barh(np.arange(7)+(z-1.5)*.19,vs,height=.181,color=col,linewidth=0)
        a.set_title(ttl,size=6.1,pad=2)
        a.xaxis.set_major_locator(MaxNLocator(2))
    bb=[]; metrics=[]
    limit=np.ceil(runs.excess_pp.abs().max())
    norm=AsinhNorm(linear_width=.009,vmin=-limit,vmax=limit)
    cmap=LinearSegmentedColormap.from_list("signed",["#184F81","#6CABD0","#E6E9E5","#E98854","#9C361F"])
    for j,(v,cond) in enumerate(zip(AL,CON[1:])):
        x=.526+j*.117
        table=runs[runs.condition==cond].pivot(index="task",columns="seed",values="excess_pp").loc[list(TASK),SEEDS]
        a=ax([x,.529,.066,.300]);bb.append(a)
        im=a.imshow(table,aspect="auto",interpolation="nearest",norm=norm,cmap=cmap)
        a.set_xticks(np.arange(6)-.5,minor=True);a.set_yticks(np.arange(8)-.5,minor=True)
        a.grid(which="minor",color="white",linewidth=.35);a.tick_params(which="both",bottom=False,left=False,labelbottom=False,labelleft=False)
        for sp in a.spines.values(): sp.set_visible(False)
        text(x+.050,.892,f"α = {v:g}",size=6.6)
        text(x+.033,.853,"Seeds",size=5.5)
        text(x+.092,.853,"Mean",size=5.5)
        tab=ax([x+.067,.529,.049,.300]);tab.set(xlim=(0,1),ylim=(6.5,-.5));tab.axis("off")
        for i,(task,line) in enumerate(table.iterrows()):
            mean=line.mean();half=t.ppf(.975,4)*line.sem()
            metrics.append((task,v,mean,mean-half,mean+half))
            tab.text(.5,i,f"{mean:.3f}" if abs(mean)<.02 else f"{mean:.2f}",ha="center",va="center",size=5.5)
    pd.DataFrame(metrics,columns=["task","alpha","mean_pp","ci_low_pp","ci_high_pp"]).to_csv(OUT/"paired_summary.csv",index=False)
    cb=fig.colorbar(im,cax=ax([.495,.529,.009,.300]),orientation="vertical")
    cb.ax.yaxis.set_ticks_position("left")
    cb.set_ticks([-limit,-1,-.01,0,.01,1,limit],labels=[f"−{limit:g}","−1","−.01","0",".01","1",f"{limit:g}"])
    cb.ax.minorticks_off(); cb.ax.tick_params(length=1.5,pad=1,labelsize=5.2)
    text(.749,.498,"Non-IID − IID test error (pp)",size=6.2)
    panel_letter(.009,.436,"c")
    panel_letter(.621,.436,"d")
    cs=[]
    for i,(task,name) in enumerate(TASK.items()):
        x=.067+(i%4)*.145;y=[.281,.065][i//4]
        w=.095
        a=ax([x,y,w,w*7.0866/5.05]);cs.append(a)
        vals=non[non.task==task].sort_values("seed")
        xx=vals.iid_best.to_numpy()*100; yy=vals.best.to_numpy()*100
        lo=min(xx.min(),yy.min());hi=max(xx.max(),yy.max());p=(hi-lo)*.13
        limits=[lo-p,hi+p]
        a.plot(limits,limits,ls="--",lw=.65,color="#91999C")
        for j,cond in enumerate(CON[1:]):
            group=vals[vals.condition==cond]
            assert len(group)==5
            a.scatter(100*group.iid_best,100*group.best,s=[23,16,13,7][j],
                      facecolors="none" if j<3 else COLS[j],edgecolors=COLS[j],
                      marker=MARKS[j],linewidths=.65,zorder=3+j)
        a.set(xlim=limits,ylim=limits,aspect="equal")
        ticks=MaxNLocator(2,min_n_ticks=2).tick_values(*limits)
        ticks=ticks[(ticks>=limits[0])&(ticks<=limits[1])]
        if len(ticks)<2: ticks=np.linspace(lo,hi,2)
        a.set_xticks(ticks);a.set_yticks(ticks)
        a.set_xticklabels([f"{v:.3g}" for v in ticks]);a.set_yticklabels([f"{v:.3g}" for v in ticks])
        a.tick_params(labelsize=5.2,length=2,pad=1)
        a.set_title(name,fontsize=5.95,pad=2)
    text(.022,.234,"Non-IID test error (%)",size=6.2,rotation=90,rotation_mode="anchor")
    text(.32,.018,"IID test error (%)",size=6.2)
    key=ax([.493,.069,.12,.13]);key.axis("off")
    key.legend(handles=[Line2D([],[],ls="none",marker=m,ms=3.2,color=c,
                     markerfacecolor="none" if j<3 else c,label=f"α = {v:g}")
                     for j,(v,c,m) in enumerate(zip(AL,COLS,MARKS))]
               +[Line2D([],[],ls="--",lw=.7,color="#91999C",label="Equal error")],
               loc="center",fontsize=5.4,borderaxespad=0,handlelength=1.3,labelspacing=.25)
    # Colour and text together distinguish exact zeros, tiny signed values and large rebounds.
    conds=["iid",CON[-1]]
    bytask=runs[runs.condition.isin(conds)].groupby(["task","condition"])
    delta=bytask.late_pp.mean().unstack().loc[list(TASK),conds]
    med=bytask.selected.median().unstack().loc[list(TASK),conds]
    pd.concat({"last_minus_selected_pp":delta,"median_selected_round":med},axis=1).to_csv(OUT/"selection_summary.csv")
    d=ax([.75,.082,.117,.270]);rows(d,True)
    text(.807,.411,"Last − selected (pp)",size=5.9)
    text(.936,.411,"Selected round",size=5.9)
    text(.936,.384,"(median)",size=5.4)
    cap=abs(delta.to_numpy()).max()
    dc=LinearSegmentedColormap.from_list("checkpoint",["#3983AB","#EFF3F2","#DE8555"])
    d.imshow(delta.to_numpy(),aspect="auto",interpolation="nearest",
             norm=AsinhNorm(linear_width=.005,vmin=-cap,vmax=cap),cmap=dc)
    d.set(xticks=[0,1],xticklabels=["IID","α = 0.01"])
    d.xaxis.tick_top();d.tick_params(axis="x",length=0,pad=2)
    for sp in d.spines.values(): sp.set_visible(False)
    for (i,j),v in np.ndenumerate(delta.to_numpy()):
        # Scientific notation is reserved for values too small for three decimals.
        lab=("0" if v==0 else f"{v:+.5f}" if abs(v)<.0005 else
             f"{v:+.3f}" if abs(v)<.1 else f"{v:+.2f}").replace("-","−")
        d.text(j,i,lab,ha="center",va="center",fontsize=5.2)
    da=ax([.891,.082,.088,.270]);rows(da,False)
    selected_styles=[("IID","o","#485860"),("α = 0.01","D",COLS[-1])]
    for j,(_,m,col) in enumerate(selected_styles):
        y=np.arange(7)+(j-.5)*.29
        da.hlines(y,0,med.iloc[:,j],lw=.9,color=col)
        da.scatter(med.iloc[:,j],y,marker=m,s=8,color=col)
    da.set(xlim=(-65,1070),xticks=[0,1000])
    da.legend(handles=[Line2D([],[],marker=m,ms=3,lw=.9,color=col,label=name)
                       for name,m,col in selected_styles],
              loc="center",bbox_to_anchor=(.5,-.19),ncol=2,fontsize=5.7,
              handlelength=1,columnspacing=.65,handletextpad=.3)
    fig.canvas.draw()
    scripts=Path(os.getenv("NATURE_FIGURE_SCRIPTS",Path.home()/".codex/skills/nature-figure/scripts"))
    if scripts.is_dir():
        sys.path.insert(0,str(scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,axes=aa+bb+cs,panel_ids=list("ABCDEFGHIJKLMN"),
            row_groups=[list("ABC"),list("DEFG"),list("HIJK"),list("LMN")],
            column_groups=[list("HL"),list("IM"),list("JN")],strict=True,json_out=OUT/"alignment.json")
    fig.savefig(OUT/"fig3_training_v5.pdf",dpi=400)
    fig.savefig(OUT/"fig3_training_v5.svg",dpi=400)
    fig.savefig(OUT/"fig3_training_v5.png",dpi=400)
    from PIL import Image
    with Image.open(OUT/"fig3_training_v5.png") as img:
        img.thumbnail((1500,1500));img.save(OUT/"preview.png")
    plt.close(fig)


if __name__=="__main__":
    main()
