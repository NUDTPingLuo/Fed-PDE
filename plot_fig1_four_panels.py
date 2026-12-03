"""Render Fig. 1. Rebuild panel_fields.npz with prepare_fig1_fields.py if needed."""
from pathlib import Path
import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent
R = ROOT / 'results'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--spatial-preview',action='store_true',
                    help='Add spatial-derivative controls to panel d in a separate output directory.')
spatial=parser.parse_args().spatial_preview
BASE = ROOT / 'output/fig1_four_panels'
OUT = ROOT/'output/fig1_spatial_preview' if spatial else BASE
OUT.mkdir(parents=True,exist_ok=True)
DUAL = R/'dual_input_darcy/formal'
Z = np.load(BASE/'panel_fields.npz')
INK, GREY, RULE = '#252525', '#555555', '#a8afb5'
BLUE, ORANGE, GREEN, PURPLE = '#0072B2', '#D55E00', '#007A5E', '#AA3377'
BIN = ['#347aaa','#d18c3c','#408f83','#996e9b','#617f9e',
       '#b0a545','#7763a1','#bd746b','#5794a3','#82944f']
FAMILY = [BLUE, ORANGE, GREEN, PURPLE, '#727980']
# Use a continuous mid-range ramp; avoid purple/yellow extremes for nearby rho values.
rank_rgb=plt.get_cmap('viridis')(np.linspace(.30,.82,256))[:,:3]
RANK=LinearSegmentedColormap.from_list('soft_viridis',.78*rank_rgb+.22,N=256)
RHO_NORM = Normalize(.70,.95)
INPUT_MARKERS=('^','s')
SIGNED = LinearSegmentedColormap.from_list('field',['#00426a',BLUE,'#a2cfe3','#fafafa','#f2c5a4',ORANGE,'#883900'],N=257)
W,H=180,157
# Logical layout rows; physical page follows the 869:521 reference.
PAGE_H=W*521/869
Y_MM=PAGE_H/H
x_offset=0  # Local origin for each lower panel.
row_offset=0  # Extra height belongs to the top row's allocation + count strip.
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],'font.size':6.4,'text.color':INK,
                     'axes.labelcolor':INK,'xtick.color':GREY,'ytick.color':GREY,
                     'axes.edgecolor':RULE,'axes.linewidth':.55,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(W/25.4,PAGE_H/25.4),facecolor='white')
def ax(x,y,w,h):
    return fig.add_axes([(x+x_offset)/W,1-(y+row_offset+h)/H,w/W,h/H])
def txt(x,y,s,size=6.5,ha='left',weight='normal',color=INK):
    return fig.text((x+x_offset)/W,1-(y+row_offset)/H,s,ha=ha,va='center',fontsize=size,weight=weight,color=color)
def line(x,y,u,v,color=RULE,lw=.5):
    fig.add_artist(Line2D([(x+x_offset)/W,(u+x_offset)/W],[1-(y+row_offset)/H,1-(v+row_offset)/H],transform=fig.transFigure,color=color,lw=lw))
def arrow(x,y,u,v):
    fig.add_artist(FancyArrowPatch(((x+x_offset)/W,1-(y+row_offset)/H),((u+x_offset)/W,1-(v+row_offset)/H),transform=fig.transFigure,
                                  arrowstyle='-|>',mutation_scale=8,color=GREY,lw=.8))
def letter(x,y,k):
    # Lift the tag 3 print points above the row anchor, independent of page size.
    txt(x,y-3*H/(72*fig.get_figheight()),k,9,weight='bold')
def noframe(a): a.set_axis_off()
def image(x,y,w,h,data,**kw):
    a=ax(x,y,w,h);a.imshow(data,interpolation='nearest',aspect='auto',**kw);noframe(a);return a
def tick(a): a.tick_params(length=2,width=.55,pad=1,labelsize=5.8)
def centered_key(cx,y,items):
    handles=[Line2D([],[],marker=m,linestyle='none',color=c,markersize=3.6,label=s) for c,m,s in items]
    return fig.legend(handles=handles,loc='center',bbox_to_anchor=((cx+x_offset)/W,1-(y+row_offset)/H),
                      bbox_transform=fig.transFigure,ncol=len(items),frameon=False,
                      borderpad=0,borderaxespad=0,handlelength=.9,handletextpad=.35,columnspacing=1.8,fontsize=6)
letter(2,12,'a')
letter(101,12,'b')
# Spatial illustration and the independent distribution-level statistic.
maps=Z['maps']
map_axes=[]
map_h=17.5
map_w=map_h*Y_MM
for j,(cx,title,cap) in enumerate([(18,'Permeability',.22),(42,'Pressure',.82)]):
    txt(cx,12,title,6.4,'center')
    for i,y0 in enumerate([18,38]):
        field_ax=image(cx-map_w/2,y0,map_w,map_h,maps[2*j+i].T,origin='lower',cmap='viridis',vmin=0,vmax=cap)
        map_axes.append(field_ax)
        # Offset the frame onto the white page, leaving the entire data raster visible.
        border='#9DBDCE' if j==0 else ('#E9B58B','#88451F')[i]
        pad=.044
        field_ax.add_patch(Rectangle((-pad,-pad),1+2*pad,1+2*pad,transform=field_ax.transAxes,
                                     fill=False,edgecolor=border,lw=1.15,clip_on=False))
    bx=cx+map_w/2+1.3
    image(bx,18,1,37.5,np.linspace(cap,0,256)[:,None],origin='upper',cmap='viridis',vmin=0,vmax=cap)
    txt(bx+1.4,19,f'{cap:.2f}',5.3);txt(bx+1.4,54.5,'0',5.3)
for y,title in [(26.75,'Low'),(46.75,'High')]:txt(10.7,y,title,6.3,'right')
upper_label_y=71.5
for j,cx in enumerate((18,42)):
    low,high=maps[2*j:2*j+2].mean(axis=(1,2))
    txt(cx,60.3,f'{low:.3f} → {high:.3f}',5.6,'center')
prompt=txt(30,69,'Partition by solution?',6.4,'center',color='#175e80')
prompt.set_bbox(dict(boxstyle='round,pad=.32,rounding_size=.6',
                     facecolor='#f3f8fb',edgecolor='#5892ac',linewidth=.65))
m=pd.read_csv(R/'input_matched_geometry_pool1536_v3/darcy/partition_metrics.csv')
seeds=[0,1,42,999,2026]
txt(77,12,'Paired distance shifts',6.5,'center')
centered_key(77,17,[(BLUE,'s','Input'),(ORANGE,'D','Pressure')])
shifts=[]
for k in ('full_input_w1','response_sample_w1'):
    v=m[m.arm.isin(['low','high'])].pivot(index='seed',columns='arm',values=k).loc[seeds]
    shifts.append((v['high']-v['low']).to_numpy())
a=ax(66,22,28,42)
ys=np.arange(len(seeds))[::-1]+1.35
a.axvline(0,color=RULE,ls=':',lw=.6,zorder=0)
for j,yrow in enumerate([*ys,0]):
    is_mean=j==len(seeds)
    pair=[v.mean() if is_mean else v[j] for v in shifts]
    a.plot(pair,[yrow]*2,color='#1864a0' if is_mean else '#32a0c7',lw=1.45 if is_mean else .95,zorder=1)
    for value,marker,col in zip(pair,('s','D'),(BLUE,ORANGE)):
        a.plot(value,yrow,marker=marker,ms=3.7 if is_mean else 3,mec=col,
               mfc=col if is_mean else 'white',mew=.75,zorder=2)
a.axhline(.68,color='#dde5e3',lw=.5)
a.set(xlim=(-.035,.55),ylim=(-.45,ys[0]+.5),xticks=[0,.25,.5],
      yticks=[*ys,0],yticklabels=[*map(str,seeds),'Mean'])
tick(a);a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0)
txt(80,upper_label_y,'ΔW₁ (High − Low)',6.1,'center')
# Native field tiles and the actual allocation. Colour stripe is bin identity,
# not a second encoding of either field magnitude or allocation fraction.
left_c,right_c=119.45,162
txt(left_c,12,'Ten Burgers bins',6.8,'center');txt(right_c,12,'Dirichlet allocation (α = 0.1)',6.5,'center')
fields=Z['fields']; mag=np.max(abs(fields)); norm=TwoSlopeNorm(vmin=-mag,vcenter=0,vmax=mag)
tile_axes=[]
for j,field in enumerate(fields):
    x=101+7.5*(j%5); y=17+(j//5)*14.5
    tile_axes.append(image(x,y,6.9,10,field.T,origin='lower',cmap=SIGNED,norm=norm))
    line(x,y-.55,x+6.9,y-.55,BIN[j],1.35)
    txt(x+3.45,y+11.9,str(j+1),5.6,'center')
arrow(138.4,31.5,143.7,31.5)
counts=Z['counts'].T
frac=counts/counts.sum(1,keepdims=True)
sizes=counts.sum(axis=0)
assert len(sizes)==10 and sizes.sum()==len(Z['labels'])
np.testing.assert_allclose(frac.sum(axis=1),1)
bin_rgb=np.array([to_rgb(col) for col in BIN])
def share_rgb(weights):
    return 1-weights[:,:,None]*(1-bin_rgb[:,None,:])
fills=share_rgb(frac)
allocation_w=32*Y_MM
grid=ax(right_c-allocation_w/2,16,allocation_w,32)
grid.set(xlim=(-.5,9.5),ylim=(9.5,-.5),aspect='equal',xticks=[],yticks=[])
grid.set_axis_off()
for i,col in enumerate(BIN):
    grid.add_patch(Rectangle((-1.12,i-.42),.35,.84,facecolor=col,edgecolor='none',clip_on=False))
    for client,rgb in enumerate(fills[i]):
        grid.add_patch(Rectangle((client-.435,i-.435),.87,.87,facecolor=rgb,
                                 edgecolor='#d6dfe4',linewidth=.34))
bin_sizes=np.bincount(Z['labels'],minlength=len(fields))
np.testing.assert_array_equal(bin_sizes,counts.sum(axis=1))
mean_size=sizes.mean()
count_axes=[]
for cx,values,label in [(left_c,bin_sizes,'Solution bin'),(right_c,sizes,'Client')]:
    hist=ax(cx-allocation_w/2,50.5,allocation_w,14)
    count_axes.append(hist)
    if label=='Client':
        bottom=np.zeros_like(sizes)
        for col,segment in zip(BIN,counts):
            hist.bar(np.arange(len(values)),segment,bottom=bottom,color=col,width=.76,linewidth=0)
            bottom=bottom+segment
        np.testing.assert_array_equal(bottom,sizes)
    else:
        hist.bar(np.arange(len(values)),values,color=BIN,width=.76,linewidth=0)
    hist.axhline(mean_size,color=GREY,ls='--',lw=.6)
    hist.set(xlim=grid.get_xlim(),ylim=(0,max(bin_sizes.max(),sizes.max(),2*mean_size)*1.05),
             xticks=[0,4,9],xticklabels=['1','5','10'],yticks=[0,mean_size,2*mean_size],ylabel='Samples')
    hist.yaxis.label.set_size(5.8);hist.yaxis.labelpad=1;tick(hist)
    txt(cx,upper_label_y,label,6,'center')
row_offset=10
letter(2,76,'c')
letter(84,76,'d')
x_offset=82
# Contrast units are intentionally kept on different axes.
txt(51.5,75,'A: both scales, all source families     B: one scale, all families     C: both scales, one family',
    5.7,'center',color='#666666')
centered_key(51.5,80,[(BLUE,'o','B−A'),(ORANGE,'D','B−C')])
panels=[(9,36,'Geometry: ΔW₁',('geometry', ['raw_input_w1','canonical_input_w1','pressure_w1']),
         ['Raw','Canon.','Pressure'],(-.6,.6),[-.5,0,.5]),
        (55,15,'Δ update variance',('probe',['update_variance']),[''],(-1.25,.85),[-1,0,.5]),
        (79,15,'Δ test error (pp)',('train',['test_relative_l2']),[''],(-.14,.75),[0,.3,.6])]
for left,w,title,(file,cols),labs,ylim,ticks in panels:
    txt(left+w/2,85,title,6.2,'center')
    a=ax(left,89,w,20);tick(a);a.axhline(0,color=RULE,lw=.6,ls='--',zorder=0)
    for j,k in enumerate(cols):
        p=pd.read_csv(DUAL/(file+'_paired.csv')).pivot(index='seed',columns='contrast',values=k).loc[seeds]
        for i,(name,col,mk) in enumerate([('B-A',BLUE,'o'),('B-C',ORANGE,'D')]):
            vals=p[name].values*(100 if file=='train' else 1)
            center=j+(-.17 if i==0 else .17)
            a.scatter(center+np.linspace(-.065,.065,5),vals,s=5,color=col,alpha=.35,linewidths=0)
            a.errorbar(center,vals.mean(),yerr=t.ppf(.975,4)*vals.std(ddof=1)/np.sqrt(5),
                       fmt=mk,ms=3.1,color=col,lw=.75,capsize=1.7,zorder=4)
    a.set(xlim=(-.5,len(cols)-.5),ylim=ylim,yticks=ticks,xticks=range(len(cols)) if len(cols)>1 else [],
          xticklabels=labs if len(cols)>1 else [])
rank_center=(9+94)/2  # Centre of the three quantitative axes above.
txt(rank_center,119,'Ranking five-step update disagreement (Spearman ρ)',6.6,'center')
keys=['rho_input_w1','rho_solution_bin_w1','rho_full_solution_w1']
vals=np.array([pd.read_csv(R/f'experiment_c3/formal/{task}/by_pool.csv')[keys].mean() for task in ('burgers','darcy')])
if spatial:
    rows=[]
    for task in ('burgers','darcy'):
        base=pd.read_csv(R/f'experiment_c3/formal/{task}/by_pool.csv').set_index('pool').sort_index()
        extended=pd.read_csv(R/f'experiment_c3_spatial/formal/{task}/by_pool.csv').query("window=='all'")
        row=[base.rho_input_w1.mean()]
        for res,key in [('bin',keys[1]),('full',keys[2])]:
            df=extended[extended.resolution==res].set_index('pool').sort_index()
            assert len(df)==5 and df.index.equals(base.index)
            np.testing.assert_allclose(df.rho_input,base[keys[0]])
            np.testing.assert_allclose(df.rho_value,base[key])
            assert df[['n_valid_rho_spatial','n_valid_rho_value']].eq(3).all().all()
            row.extend([df.rho_value.mean(),df.rho_spatial.mean()])
        rows.append(row)
    vals=np.array(rows)
    centers=[20,38,53,72,87]
    for cx,title in [(20,'Input'),(45.5,'Ten solution bins'),(79.5,'Full solution field')]:
        txt(cx,124,title,6.2,'center')
    for cx,title in zip(centers,['Raw','Value','Value + ∇','Value','Value + ∇']):
        txt(cx,129,title,5.7,'center')
    line(31,126.5,60,126.5);line(65,126.5,94,126.5)
    cell_y,width,task_x=131.5,14.5,11.5
else:
    centers=[rank_center+(j-1)*21 for j in range(3)]
    for cx,s in zip(centers,['Input','Solution bins','Full solution']):txt(cx,124,s,6,'center')
    cell_y,width,task_x=127.5,20,rank_center-36
for i,s in enumerate(['Burgers','Darcy']):
    txt(task_x,cell_y+2.5+6*i,s,6.3,'right')
    for j,v in enumerate(vals[i]):
        cell=ax(centers[j]-width/2,cell_y+6*i,width,5.2)
        face=RANK(RHO_NORM(v))
        cell.set_facecolor(face);cell.set_xticks([]);cell.set_yticks([])
        for spine in cell.spines.values():spine.set_visible(False)
        rgb=np.asarray(face[:3])
        luminance=np.dot(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
        cell.text(.5,.5,format(v,'.3f' if spatial else '.2f'),color='black' if luminance>.179 else 'white',ha='center',va='center',transform=cell.transAxes,fontsize=6.6)
bar_y=cell_y+13.5
image(rank_center-14,bar_y,28,1.35,np.linspace(RHO_NORM.vmin,RHO_NORM.vmax,256)[None,:],cmap=RANK,norm=RHO_NORM)
txt(rank_center-15.5,bar_y+.7,'0.70',5.6,'right');txt(rank_center+15.5,bar_y+.7,'0.95',5.6)
x_offset=-99
# Axis-free point clouds: no jitter, no fabricated correspondences.
def project(z):
    ar=z.reshape(len(z),-1).astype(float); ar-=ar.mean(0)
    va,ve=np.linalg.eigh(ar@ar.T);return ve[:,-2:][:,::-1]*np.sqrt(va[-2:][::-1])
pool=np.load(DUAL/'seed_0/fields.npz');x,y=pool['x'],pool['y']
assert len(x)==400 and np.allclose(x[1::2],4*x[::2])
assert (np.linalg.norm((y[1::2]-y[::2]).reshape(200,-1),axis=1)/np.linalg.norm(y[::2].reshape(200,-1),axis=1)).max()<1e-10
coords=project(x/x.std((0,2,3),keepdims=True));pres=project(y[::2])
clouds=[]
for j,(left,arr) in enumerate([(101,coords),(143,pres)]):
    a=ax(left,85,35,25);clouds.append(a);noframe(a)
    for fam,c in enumerate(FAMILY):
        sl=slice(40*fam,40*(fam+1))
        if j==0:
            for q,mk in enumerate(INPUT_MARKERS):
                a.scatter(*arr[q::2][sl].T,s=5.7,marker=mk,color=c,alpha=.82,linewidths=0)
        else:a.scatter(*arr[sl].T,s=6.2,color=c,alpha=.84,linewidths=0)
    if not j:a.plot(*arr[:2].T,color=INK,lw=.75)
    for idx,mk in enumerate(INPUT_MARKERS if not j else ('o',)):
        a.scatter(*arr[idx],marker=mk,s=39,facecolors='none',edgecolors=INK,lw=.95,zorder=8)
txt(118.5,76.5,'Paired Darcy inputs',6.7,'center')
centered_key(118.5,81.5,[(GREY,INPUT_MARKERS[0],'(0.5κ, 0.5f)'),(GREY,INPUT_MARKERS[1],'(2κ, 2f)')])
arrow(135.8,97.5,142.6,97.5)
txt(160.5,76.5,'Pressure p',6.7,'center')
# Inset fields refer to exactly the highlighted input pair and pressure point.
# Share physical colour limits within each variable; no per-tile scaling.
txt(139,114.5,'Fields of the highlighted pair',6.5,'center')
thumb_w=6.4
thumb_h=thumb_w/Y_MM
thumb_axes=[]
for k,(cx,title,cmap) in enumerate([(119,'Permeability κ','viridis'),(139,'Source f','RdBu_r')]):
    txt(cx,121,title,5.9,'center')
    pair=x[:2,k]
    mag_pair=np.max(np.abs(pair))
    for i,y0 in enumerate([124,135]):
        thumb_axes.append(image(cx-thumb_w/2,y0,thumb_w,thumb_h,pair[i].T,origin='lower',
                                cmap=cmap,vmin=0 if k==0 else -mag_pair,vmax=mag_pair))
for i,label in enumerate(['0.5×','2×']):
    txt(112,124+i*11+thumb_h/2,label,6,'right')
txt(163,121,'Shared pressure p',5.9,'center')
image(158,136-5/Y_MM,10,10/Y_MM,y[0,0].T,origin='lower',cmap='viridis')
arrow(144,130,156.5,135);arrow(144,142,156.5,137)

fig.canvas.draw()
skill=Path(os.environ.get('NATURE_FIGURE_SCRIPTS',Path.home()/'.codex/skills/nature-figure/scripts'))
if skill.is_dir():
    sys.path.insert(0,str(skill))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    for group,ids,rows,cols,name in [
        (map_axes,['kL','kH','pL','pH'],[['kL','pL'],['kH','pH']],[['kL','kH'],['pL','pH']],'field_maps'),
        (tile_axes,list('abcdefghij'),[list('abcde'),list('fghij')],[[a,b] for a,b in zip('abcde','fghij')],'bin_tiles'),
        (count_axes,['bins','clients'],[['bins','clients']],[],'sample_counts'),
        (clouds,['in','out'],[['in','out']],[],'clouds'),
        (thumb_axes,['k0','k1','f0','f1'],[['k0','f0'],['k1','f1']],[['k0','k1'],['f0','f1']],'paired_fields')]:
        require_matplotlib_panel_alignment(fig,axes=group,panel_ids=ids,row_groups=rows,column_groups=cols,
                                          json_out=OUT/(name+'.alignment.json'),strict=True)
fig.savefig(OUT/'fig1_four_panels.png',dpi=400,facecolor='white')
fig.savefig(OUT/'fig1_four_panels.pdf',dpi=400,facecolor='white')
fig.savefig(OUT/'fig1_four_panels.svg',dpi=400,facecolor='white')
from PIL import Image
with Image.open(OUT/'fig1_four_panels.png') as preview:
    preview.thumbnail((1240,1240), Image.Resampling.LANCZOS)
    preview.save(OUT/'preview.png')
