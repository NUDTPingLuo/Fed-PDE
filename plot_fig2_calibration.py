"""Fig. 2 draft: out-of-pool response-shift calibration (dense13 protocol)."""
from pathlib import Path
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
out = root/'output/fig2_calibration'
out.mkdir(parents=True, exist_ok=True)
plt.style.use(root/'tools/skills/fed-pde-figure-style/assets/fed-pde.mplstyle')
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial'],
                     'pdf.fonttype':42,'svg.fonttype':'none'})
fig = plt.figure(figsize=(7.65, 6.30))
blue, orange, green = '#0072B2', '#D55E00', '#007A5E'
grey, rule = '#59636A', '#D3DCDD'
methods = {'input':('Input bins',blue,'s'), 'solution':('Solution bins',orange,'D'),
           'coarse_resistance':('Proxy',green,'^')}
def label(x,y,s,**style):
    fig.text(x,y,s,ha='center',va='center',**style)
def letter(x,y,s):
    label(x,y+3/(72*fig.get_figheight()),s,fontsize=10,fontweight='bold')
import json
fields=np.load(out/'held_out_fields.npz')
bins=['#347aaa','#d18c3c','#408f83','#996e9b','#617f9e','#b0a545','#7763a1','#bd746b','#5794a3','#82944f']
def gap_arrow(left,right,y):
    # Equal-length shaft and filled head, centred in each measured gap.
    x=(left+right)/2
    dx=7.5/(72*fig.get_figwidth())
    assert right-left > 2*dx
    fig.add_artist(FancyArrowPatch((x-dx,y),(x+dx,y),transform=fig.transFigure,
                   arrowstyle='simple,tail_width=.11,head_width=.51,head_length=.55',
                   mutation_scale=8,shrinkA=0,shrinkB=0,linewidth=0,
                   facecolor='#526b77'))
def pic(x,y,w,h,z,cmap,lo,hi):
    a=fig.add_axes([x,y,w,h])
    a.imshow(z,cmap=cmap,vmin=lo,vmax=hi,origin='lower',interpolation='nearest')
    a.set_axis_off()
    return a
def sub(x,y,title): label(x,y,title,fontsize=6.6)
def column_title(x,y,title):
    label(x,y,title,fontsize=7.1,color='#284957',
          bbox=dict(boxstyle='round,pad=.27,rounding_size=.23',
                    facecolor='#eaf1f3',edgecolor='none'))
letter(.015,.910,'a')
centres=(.12,.355,.595,.85)
for cx,title in zip(centres,['Reference bins','Select α','Held-out clients','Held-out example']):
    column_title(cx,.910,title)
flow_y=.824
reps=fields['reference_bins']; lim=np.max(abs(reps))
for i,z in enumerate(reps):
    x=centres[0]-.112+.046*(i%5); y=flow_y-.020-.066*(i//5)
    tile=pic(x,y,.041,.063,z,'RdBu_r',-lim,lim)
    tile.set_anchor('S')
    fig.add_artist(Line2D([x,x+.041],[y+.041*fig.get_figwidth()/fig.get_figheight()]*2,color=bins[i],lw=1.35,transform=fig.transFigure))
cal=pd.DataFrame(json.loads((root/'results/alpha_recalibration/formal/burgers/seed_0_calibration.json').read_text())['scan'])
selected=cal[(cal.method=='solution') & np.isclose(cal.alpha,float(fields['chosen_alpha']))]
assert selected.rep.nunique()==len(selected)==3
means=cal.loc[cal.method=='solution'].groupby('alpha').excess.mean().sort_index(ascending=False)
target=.30
chosen=float(fields['chosen_alpha'])
assert len(means)==13 and np.isclose((means-target).abs().idxmin(),chosen)
# One measured mean per candidate. Highlight the frozen winner, not the
# intercept of a fitted curve; the connecting line is only a visual guide.
choose=fig.add_axes([centres[1]-.073,flow_y-.036,.146,.083])
choose.set_xscale('log')
choose.set(xlim=(13,.007),ylim=(-.025,.41),xticks=[],yticks=[])
choose.set_axis_off()
choose.axhline(target,ls=(0,(2,2)),lw=.65,color=grey,zorder=0)
choose.plot(means.index,means.values,lw=.9,marker='o',ms=2.1,color='#80919b')
choose.plot(chosen,selected.excess.mean(),'D',color=orange,ms=4.5)
choose.text(8,.342,'Target 0.30',ha='left',va='bottom',fontsize=5.6)
for endpoint in [10,.01]:
    choose.text(endpoint,-.040,f'{endpoint:g}',va='top',ha='center',fontsize=5.3)
label(centres[1],.771,f'α = {chosen:.4f}',fontsize=6.5,color='#974800')
label(centres[1],.744,f'Calibration mean: {selected.excess.mean():.3f}',fontsize=6.5)
counts=fields['counts']
card=fig.add_axes([centres[2]-.107,flow_y-.090,.214,.151]);card.set(xlim=(0,1),ylim=(-.42,3.1));card.axis('off')
for row,idx in enumerate([0,1,9]):
    y=[2.65,1.62,.02][row]
    card.add_patch(Rectangle((.015,y-.24),.16,.47,ec=grey,fc='#eff5f7',lw=.8))
    card.plot([.095,.095],[y-.24,y-.33],color=grey,lw=.7)
    card.plot([.045,.145],[y-.33]*2,color=grey,lw=.7)
    card.text(.095,y,str(idx+1),ha='center',va='center',fontsize=5.6)
    left=.25
    for cnt,col in zip(counts[idx],bins):
        width=.72*cnt/40
        card.add_patch(Rectangle((left,y-.17),width,.34,color=col,lw=0))
        left+=width
card.text(.095,.76,'...',ha='center',va='center',fontsize=7,color=grey)
mat=fields['pair_w1']
mx=pic(centres[3]-.06,flow_y-.057,.12,.114,mat,'viridis',0,mat.max())
mx.set_ylim(9.5,-.5)
cb=fig.add_axes([.913,flow_y-.047,.008,.094]); cb.set_axis_off()
cb.imshow(np.linspace(mat.max(),0,128)[:,None],cmap='viridis',aspect='auto')
for y_tick,txt in [(flow_y+.047,f'{mat.max():.2f}'),(flow_y-.047,'0')]:
    fig.text(.926,y_tick,txt,fontsize=5.4,va='center')
label(centres[3],.744,'Response shift: %.3f'%float(fields['example_shift']),fontsize=6.5)
letter(.015,.648,'b')
letter(.612,.648,'c')
# Column headings occur once, on one baseline. Field names identify rows;
# charts and labels in both task rows share the same column centres.
field_c,sweep_c,shift_c=.079,.265,.492
for cx,title in [(field_c,'Solution fields'),(sweep_c,'Calibration sweep'),(shift_c,'Held-out shift')]:
    column_title(cx,.648,title)
scan_axes=[]; bar_axes=[[],[]]; outcomes=[]; contrasts=[]
for j,(task,title) in enumerate([('burgers','Burgers (ν = 0.005)'),('darcy','Darcy (β = 0.01)')]):
    path=root/'results/alpha_recalibration/formal'/task
    raw=pd.read_csv(path/'by_target_raw.csv').query("grid == 'dense13'")
    pool=pd.read_csv(path/'by_pool.csv').query("grid == 'dense13'").pivot(index='seed',columns='method',values='mae')
    assert len(pool)==5 and raw.groupby(['method','target','seed']).size().eq(3).all()
    records=[]; paired_rows=[]
    for seed in pool.index:
        q=json.loads((path/f'seed_{seed}_calibration.json').read_text())
        records.extend(dict(seed=seed,**r) for r in q['scan'] if r['method']!='random')
        ev=pd.DataFrame(json.loads((path/f'seed_{seed}_evaluation.json').read_text())['scan'])
        ref=ev.query("method=='random'").set_index('rep')
        for r in raw[(raw.seed==seed)&(raw.target==.30)].itertuples():
            match=ev[(ev.method==r.method)&(ev.rep==r.rep)&np.isclose(ev.alpha,r.alpha)]
            assert len(match)==1
            rec=match.iloc[0]
            dx=rec.xw-ref.loc[r.rep,'xw']; dy=rec.yw-ref.loc[r.rep,'yw']
            np.testing.assert_allclose(dy,r.achieved,atol=1e-8)
            paired_rows.append((r.method,seed,dx,dy))
    geom=pd.DataFrame(paired_rows,columns=['method','seed','dx','dy']).groupby(['method','seed']).mean()
    curves=pd.DataFrame(records).groupby(['method','alpha','seed']).excess.mean()
    mid=.490-.307*j
    sub(field_c,mid+.106,'Burgers velocity' if not j else 'Darcy pressure')
    tile=fields[task]; mag=np.abs(tile).max(); lo=0 if j else -mag
    for i,z in enumerate(tile):
        last_field=pic(field_c-.043,mid+.020-i*.071,.086,.069,z,'viridis' if j else 'RdBu_r',lo,mag)
    sc=fig.add_axes([sweep_c-.089,mid-.087,.178,.174]);scan_axes.append(sc)
    sc.set_xscale('log');sc.set(xlim=(12,.008),xticks=[10,1,.1,.01],xticklabels=['10','1','0.1','0.01'],
        ylim=(-.05,.52),yticks=[0,.15,.30,.45],ylabel='Shift')
    sc.minorticks_off();sc.tick_params(length=2,pad=1)
    sc.set_xlabel('Dirichlet α',labelpad=1)
    for col,(key,end,ticks,ttl) in enumerate([('dx',.168,[0,.08,.16],'Raw-input shift'),('dy',.38,[0,.15,.30],'Solution shift')]):
        bar_y=mid+.031 if not col else mid-.108
        label(shift_c,bar_y+.085,'Raw input' if not col else 'Solution',fontsize=6.3)
        ax=fig.add_axes([shift_c-.082,bar_y,.164,.071]);bar_axes[col].append(ax)
        if col: ax.axvline(.30,color=grey,lw=.75,ls='--')
        for idx,m in enumerate(pool_m for pool_m in methods if pool_m in pool):
            v=geom.loc[m,key].to_numpy()
            assert len(v)==5 and np.all((v>=0)&(v<end))
            _,c,mk=methods[m]
            ax.barh(idx,v.mean(),height=.48,color=c,alpha=.40)
            ax.scatter(v,idx+np.linspace(-.11,.11,len(v)),s=10,marker=mk,facecolor='white',edgecolor=c,linewidth=.65,zorder=3)
        plotted=[m for m in methods if m in pool]
        ax.set(xlim=(0,end),xticks=ticks,ylim=(len(plotted)-.45,-.55),
               yticks=range(len(plotted)),yticklabels=[methods[m][0].removesuffix(' bins') for m in plotted])
        ax.tick_params(axis='x',length=2,pad=1)
        ax.tick_params(axis='y',length=0,pad=2,labelsize=5.3)
    for off,(m,(n,c,mk)) in enumerate(methods.items()):
        if m not in pool:continue
        w=curves.loc[m].unstack().sort_index()
        sc.plot(w.index,w.mean(axis=1),color=c,marker=mk,ms=2.1,lw=1,label=n)
        sc.fill_between(w.index,w.mean(axis=1)-w.sem(axis=1),w.mean(axis=1)+w.sem(axis=1),color=c,alpha=.12,lw=0)
        r=raw[raw.method==m]
        parts=[]
        for target,group in r.groupby('target',sort=True):
            ok=group.hit.astype(bool)
            parts.append([((~ok)&(group.achieved<target)).sum(),ok.sum(),((~ok)&(group.achieved>target)).sum()])
        assert np.shape(parts)==(3,3) and np.all(np.sum(parts,axis=1)==15)
        outcomes.append(parts)
    sc.legend(loc='upper left',frameon=False,fontsize=5.3,borderaxespad=.15,
              handlelength=1.05,labelspacing=.12,handletextpad=.35)
    ps=pd.read_csv(path/'paired_summary.csv')
    for m in ('input','coarse_resistance'):
        if m not in pool:continue
        r=ps[(ps['first']=='dense13/'+m)&(ps.second=='dense13/solution')].iloc[0]
        v=(pool[m]-pool.solution).to_numpy()
        np.testing.assert_allclose(v.mean(),r.mae_first_minus_second)
        contrasts.append((m,v,r))
stack_axes=[]
palette=['#b2c5d6','#197875','#dc9054']
values=np.array(outcomes)
for t,target in enumerate([.05,.15,.30]):
    y=.552-.128*t
    label(.8495,y+.099,f'Target {target:.2f}',fontsize=6.6)
    ax=fig.add_axes([.725,y,.249,.087]);stack_axes.append(ax)
    for i,counts_row in enumerate(values[:,t]):
        start=0
        for k,(v,c) in enumerate(zip(counts_row,palette)):
            if v:
                ax.barh(i,v,left=start,height=.77,color=c)
                ax.text(start+v/2,i,str(v),ha='center',va='center',fontsize=5.3,color='white' if k==1 else '#203444')
            start+=v
    ax.set(xlim=(0,15),ylim=(4.5,-.5),xticks=[],yticks=range(5),
           yticklabels=['Burgers (input)','Burgers (solution)','Darcy (input)','Darcy (solution)','Darcy (proxy)'])
    ax.tick_params(length=0,pad=2,labelsize=5.6)
    for sp in ax.spines.values():sp.set_visible(False)
fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(palette,['Below','Within','Above'])],
           loc='center',bbox_to_anchor=(.8495,.266),ncol=3,fontsize=5.9,frameon=False)
sub(.8495,.220,'Paired MAE difference')
a=fig.add_axes([.725,.082,.249,.111]);a.axvline(0,color=grey,lw=.7,ls='--')
for i,(m,v,r) in enumerate(contrasts):
    y=2-i; _,c,mk=methods[m];mu=v.mean()
    a.scatter(v,y+.23+np.linspace(-.05,.05,5),s=9,marker=mk,facecolor='white',edgecolor=c,linewidths=.6)
    a.errorbar(mu,y,xerr=[[mu-r.ci95_low],[r.ci95_high-mu]],fmt=mk,color=c,ms=3.5,lw=1,capsize=1.8)
a.set(ylim=(-.42,2.62),yticks=[2,1,0],yticklabels=['Burgers (input)','Darcy (input)','Darcy (proxy)'],
      xlabel='Baseline MAE − solution-bin MAE',xticks=[-.04,0,.04,.06])
a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0,pad=2);a.tick_params(axis='x',length=2,pad=1)
fig.canvas.draw()
# Match the visible lower edges (including axis labels), keeping the top
# of the MAE plot fixed relative to its heading.
renderer=fig.canvas.get_renderer()
b_bottom=min(artist.get_tightbbox(renderer).y0
             for artist in (last_field,scan_axes[-1],bar_axes[1][-1]))
dy=(b_bottom-a.get_tightbbox(renderer).y0)/fig.bbox.height
pos=a.get_position()
a.set_position([pos.x0,pos.y0+dy,pos.width,pos.height-dy])
# imshow adjusts its axes to preserve a square field: use the final edges,
# not the allocated column widths, to centre the three process connectors.
tiles_right=centres[0]+.113
key_edges=choose.get_position()
clients=card.get_position()
for left,right in [(tiles_right,key_edges.x0),(key_edges.x1,clients.x0+.015*clients.width),
                   (clients.x0+.97*clients.width,mx.get_position().x0)]:
    gap_arrow(left,right,flow_y)
fig.canvas.draw()
bottom_gap_pt=abs(a.get_tightbbox(fig.canvas.get_renderer()).y0-b_bottom)*72/fig.dpi
assert bottom_gap_pt<.5, f'Panel b/c bottom gap: {bottom_gap_pt:.2f} pt'
scripts=Path(os.environ.get('NATURE_FIGURE_SCRIPTS',Path.home()/'.codex/skills/nature-figure/scripts'))
if scripts.is_dir():
    sys.path.insert(0,str(scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    for grp,key in [(bar_axes[0],'input_shift'),(bar_axes[1],'solution_shift'),(scan_axes,'sweep')]:
        require_matplotlib_panel_alignment(fig,axes=grp,panel_ids=['upper','lower'],row_groups=[],
                  column_groups=[['upper','lower']],json_out=out/(key+'_alignment.json'),strict=True)
    require_matplotlib_panel_alignment(fig,axes=stack_axes,panel_ids=['low','mid','high'],
        row_groups=[],column_groups=[['low','mid','high']],json_out=out/'outcomes_alignment.json',strict=True)
fig.savefig(out/'fig2_calibration.pdf')
fig.savefig(out/'fig2_calibration.svg')
png=out/'fig2_calibration.png'
# Finish the binary before replacing the previous version in a synced directory.
from tempfile import NamedTemporaryFile
with NamedTemporaryFile(dir=out,suffix='.png',delete=False) as f:
    tmp=Path(f.name)
try:
    fig.savefig(tmp,dpi=400)
    os.replace(tmp,png)
finally:
    tmp.unlink(missing_ok=True)
from PIL import Image
with Image.open(out/'fig2_calibration.png') as im:
    im.thumbnail((1240,1240),Image.Resampling.LANCZOS)
    im.save(out/'preview.png')
