"""Review plates only. Run from the project root: python output/response_figures_v2/draw.py"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle, Patch
from matplotlib.colors import LinearSegmentedColormap, AsinhNorm, to_rgb
from matplotlib.ticker import MaxNLocator
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output/main_figures'
SD = Path(os.environ.get('FED_PDE_SOURCE_DATA', ROOT / 'source_data'))
plt.style.use(ROOT/'tools/skills/fed-pde-figure-style/assets/fed-pde.mplstyle')
TASK = {"antiderivative":"Antiderivative", "burgers":"Burgers", "diffusion_reaction":"Diffusion–reaction",
        "darcy":"Darcy", "shallow_water":"Shallow water", "cfd_cylinder":"Cylinder flow", "openfwi":"CurveFault-B"}
AL = [10, 1, .1, .01]
CON = ["iid"] + [f"alpha_{v:g}" for v in AL]
SEEDS = [0, 1, 42, 999, 2026]
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial'],
                     'pdf.fonttype':42,'svg.fonttype':'none','font.size':6.4,
                     'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':1.7,
                     'ytick.major.pad':1.7,'xtick.major.width':.55,'ytick.major.width':.55})
W=180
BLUE, ORANGE, TEAL, GREY, INK='#0072B2','#D55E00','#157A76','#56646D','#252525'
ZERO='#99a5aa'
BINS=['#347AAA','#D18C3C','#408F83','#996E9B','#617F9E','#B0A545','#7763A1','#BD746B','#5794A3','#82944F']
BARS=['#CBE2F1','#94BEDA','#5B98C4','#2C689F']
COLORS=['#527DA7','#579B92','#9884AC','#C58253']
MARKS=['o','s','^','D']
TASKS=['burgers','darcy']
TARGETS=[.05,.15,.30]
CONTRAST=['input_w1','shift','V_g','update_variance','best_val_pp']
TERMS=['V_mix','V_res','V_cross','V_g']
T95=t.ppf(.975,4)

def tint(c,f):
    return (1-f)+f*np.array(to_rgb(c))

def key(s,c,m,ms=3.6,openmark=False):
    return Line2D([],[],ls='none',marker=m,ms=ms,color=c,markerfacecolor='none' if openmark else c,label=s)

def dash(a,vert=False):
    (a.axvline if vert else a.axhline)(0,c=ZERO,lw=.58,ls=(0,(2,2)),zorder=1)

class Plate:
    def __init__(self,num,h):
        self.h=h
        self.name='fig'+str(num)
        self.fig=plt.figure(figsize=(W/25.4,h/25.4),dpi=300)
        self.axes={}
        self.rows=[]
        self.cols=[]
    def ax(self,name,x,y,w,h):
        assert name not in self.axes
        a=self.fig.add_axes([x/W,1-(y+h)/self.h,w/W,h/self.h])
        self.axes[name]=a
        return a
    def txt(self,x,y,s,size=6.4,ha='center',**kw):
        return self.fig.text(x/W,1-y/self.h,s,fontsize=size,ha=ha,va='center',rotation_mode='anchor',**kw)
    def letter(self,x,y,s):
        self.txt(x,y,s,9,ha='left',weight='bold')
    def legend(self,x,y,items,**kw):
        return self.fig.legend(handles=items,loc='center',bbox_to_anchor=(x/W,1-y/self.h),
            ncol=len(items),fontsize=5.95,handletextpad=.42,handlelength=1.05,columnspacing=1.3,**kw)
    def arrow(self,x,y,x2):
        self.fig.add_artist(FancyArrowPatch((x/W,1-y/self.h),(x2/W,1-y/self.h),
            transform=self.fig.transFigure,arrowstyle='simple,tail_width=.12,head_width=.52,head_length=.6',
            mutation_scale=8,shrinkA=0,shrinkB=0,linewidth=0,facecolor='#526b77'))
    def save(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(OUT / (self.name.lower() + '.pdf'), dpi=600)
        plt.close(self.fig)

def ci(series):
    v=np.asarray(series,dtype=float)
    assert v.shape==(5,) and np.isfinite(v).all()
    m=v.mean()
    w=T95*v.std(ddof=1)/np.sqrt(5)
    return m, w

def fixed_data():
    raw = pd.read_csv(SD/'Figure_3/bcd_pool_changes.csv')
    raw = raw[raw.method.isin(['solution', 'input'])]
    groups = {key: g.set_index('seed').sort_index() for key,g in raw.groupby(['task','method','target'])}
    assert len(groups) == 8 and all(list(g.index)==SEEDS for g in groups.values())
    return groups

def example(p):
    ref=np.load(SD/'Figure_2/ab_fields.npz')['reference_bins']
    stacks=pd.read_csv(SD/'Figure_3/a_composition.csv')
    ramp=LinearSegmentedColormap.from_list('field',['#00426A',BLUE,'#A2CFE3','#FAFAFA','#F2C5A4',ORANGE,'#883900'])
    p.letter(1.6,3,'a')
    p.txt(22.075,3.5,'Burgers bins')
    lim=np.abs(ref).max()
    for j,img in enumerate(ref):
        x=2.6+(j%5)*7.9
        top=9+(j//5)*8.7
        a=p.ax('tile'+str(j),x,top,7.35,7.35)
        a.imshow(img,origin='lower',interpolation='nearest',vmin=-lim,vmax=lim,cmap=ramp)
        a.set_axis_off()
        a.plot([0,1],[1.06,1.06],transform=a.transAxes,lw=1.28,c=BINS[j],clip_on=False)
    p.rows.extend([['tile'+str(k) for k in range(n,n+5)] for n in [0,5]])
    p.cols.extend([['tile'+str(k),'tile'+str(k+5)] for k in range(5)])
    p.arrow(43.4,16.9,49)
    alloc=[]
    for j,tg in enumerate(TARGETS):
        block=stacks[np.isclose(stacks.target,tg)]
        counts=block.pivot(index='client',columns='bin',values='samples').to_numpy()
        assert counts.shape==(10,10) and np.all(counts.sum(1)==40) and block.fit.nunique()==1
        x=54+j*25.0
        name='counts'+str(j)
        alloc.append(name)
        a=p.ax(name,x,8.3,21.8,16.7)
        left=np.zeros(10)
        for h,col in enumerate(BINS):
            a.bar(np.arange(10),counts[:,h],bottom=left,width=.85,color=col,lw=0)
            left+=counts[:,h]
        a.set(xlim=(-.6,9.6),ylim=(0,40),yticks=[0,20,40] if not j else [],xticks=[])
        a.tick_params(labelsize=5.2,length=1.4)
        a.spines['left'].set_visible(j==0)
        p.txt(x+10.9,3.5,'Target %.2f'%tg,6.15)
        p.txt(x+10.9,27.15,'Shift %.3f'%block['shift'].iloc[0],5.8,color=GREY)
    p.rows.append(alloc)
    p.arrow(127.7,16.9,133.3)
    history=pd.read_csv(SD/'Figure_3/a_validation.csv')
    data=history[history.fit==block.fit.iloc[0]].reset_index(drop=True)
    k=data.val_relative_l2.idxmin()
    r=data['round'].iloc[k]
    assert data.loc[k,'selected']==1
    a=p.ax('history',140,8.3,36.6,16.7)
    p.txt(158.3,3.5,'Validation error (%)',6.15)
    a.plot(data['round'],100*data.val_relative_l2,lw=.95,color=TEAL)
    a.scatter([r],[100*data.val_relative_l2.iloc[k]],s=13,marker='D',color=ORANGE,zorder=4)
    a.set(xlim=(0,1020),xticks=[0,500,1000],yticks=[50,55,60])
    a.tick_params(labelsize=5.35)
    a.set_xticks([0,r,1000])
    a.get_xticklabels()[1].set_color('#AC4B08')

def paired_grid(p,means):
    p.letter(1.6,34,'b')
    p.legend(97.45,34.2,[key('Input bins',BLUE,'s'),key('Solution bins',ORANGE,'D')])
    titles=['Δ response shift','Δ gradient disagreement','Δ update variance','Δ test error (pp)']
    scales=[[(-.018,.282,[0,.12,.24]),(-.028,.329,[0,.15,.30]),(-.0018,.023,[0,.01,.02]),(-.95,1.62,[-.75,0,.75,1.5])],
            [(-.018,.282,[0,.12,.24]),(-.028,.329,[0,.15,.30]),(-.092,.376,[0,.15,.30]),(-4.6,3.26,[-4,-2,0,2])]]
    for i,task in enumerate(TASKS):
        row=[]
        top=42.6+i*22.1
        p.txt(4.1,top+10.2,TASK[task],6.7,rotation=90)
        for j,k in enumerate(CONTRAST[1:]):
            name=f'change{i}{j}'
            row.append(name)
            x=18.5+j*41.8
            a=p.ax(name,x,top,32.5,20.4)
            if not i:
                p.txt(x+16.25,38.9,titles[j],6.2)
            lo,hi,ticks=scales[i][j]
            a.set(xlim=(-.55,1.55),ylim=(lo,hi),yticks=ticks)
            a.set_xticks([0,1],['0.15','0.30'])
            a.tick_params(axis='x',length=0,labelsize=5.8,labelbottom=bool(i))
            a.tick_params(axis='y',labelsize=5.55)
            dash(a)
            for g,tg in enumerate(TARGETS[1:]):
                for z,(method,col,symbol) in enumerate([('input',BLUE,'s'),('solution',ORANGE,'D')]):
                    v=means[task,method,tg][k].values
                    m,w=ci(v)
                    assert min(*v,m-w)>lo and max(*v,m+w)<hi,(task,k,m,w,v)
                    ctr=g+(z-.5)*.41
                    a.bar(ctr,m,.355,color=tint(col,.32),lw=0,zorder=0)
                    a.scatter(ctr+np.array([-.16,-.105,-.055,.075,.15]),v,s=4.5,facecolors='none',
                              edgecolors=tint(col,.82),lw=.5,zorder=2)
                    a.errorbar(ctr,m,yerr=w,fmt=symbol,color=col,ms=3.1,mew=.7,
                               lw=.86,capsize=1.95,zorder=3)
        p.rows.append(row)
    p.cols.extend([list(x) for x in zip(*p.rows[-2:])])
    p.txt(97.45,91.6,'Target shift',5.95)

def interval_axis(a,v,y,col,marker='D'):
    m,w=ci(v)
    a.scatter(v,y-.18+np.linspace(-.066,.066,5),s=5.8,fc='none',ec=tint(col,.85),lw=.5,zorder=3)
    a.errorbar(m,y+.13,xerr=w,fmt=marker,color=col,lw=.86,capsize=1.65,ms=3.15,mew=.75,zorder=4)
    return min(min(v),m-w),max(max(v),m+w)

def decomposition(p,means):
    s=pd.read_csv(SD/'Figure_3/c_bridge.csv').set_index(['design','arm','seed'])
    ds=[means[t,'solution',.30][TERMS] for t in TASKS]
    for d in ('fig2_fig3_bridge','fig3_fixed_alpha_bridge'):
        ds.append(s.loc[d,'high',:][TERMS]-s.loc[d,'low',:][TERMS])
    p.letter(1.6,96.6,'c')
    p.txt(149.1,97.2,'Δ gradient disagreement',6.15)
    names=['Composition','Within bin','Cross term','Total']
    rows=['Burgers','Darcy','Original search','Fixed α = 0.1']
    a=p.ax('components',28,100.6,88,21.6)
    a.set_axis_off()
    a.set(xlim=(-.5,3.5),ylim=(3.5,-.5))
    for j,title in enumerate(names):
        p.txt(39+22*j,97.2,title,6.1)
    b=p.ax('net',121.8,100.6,54.6,21.6)
    b.set(ylim=(3.5,-.5),yticks=[],xlim=(-.075,.35),xticks=[0,.15,.30])
    b.spines['left'].set_visible(False)
    dash(b,True)
    p.rows.append(['components','net'])
    for i,df in enumerate(ds):
        assert np.allclose(df.V_g,df[TERMS[:3]].sum(axis=1),atol=1e-8)
        p.txt(26.4,103.3+5.4*i,rows[i],5.85,'right')
        for j,val in enumerate(df[TERMS].mean()):
            g=abs(val)/.35
            assert g<=1
            a.add_patch(Rectangle((j-.486,i-.46),.97,.92,fc=tint(ORANGE if val>0 else BLUE,g*.93+.055),lw=0))
            a.text(j,i,f'{val:+.3f}'.replace('-','−'),size=6.12,ha='center',va='center',color=INK)
        l,h=interval_axis(b,df.V_g,i,TEAL,'o')
        b.set_xlim(min(b.get_xlim()[0],l-.018),max(b.get_xlim()[1],h+.018))
    for x1,x2 in [(6.6,26.4),(28,116),(121.8,176.4)]:
        p.fig.add_artist(Line2D([x1/W,x2/W],[1-111.4/p.h]*2,lw=.45,c='#BDCBD0',transform=p.fig.transFigure))

def differential(p,means):
    p.letter(1.6,129.6,'d')
    titles=['Input distance','Response shift','Gradient disagreement','Update variance','Test error (pp)']
    row=[]
    for j,k in enumerate(CONTRAST):
        name='control'+str(j)
        row.append(name)
        x=18.5+j*32.7
        a=p.ax(name,x,133.8,27.1,12.5)
        p.txt(x+13.55,130.25,titles[j],5.95)
        a.set(ylim=(1.5,-.5))
        a.set_yticks([0,1],['Burgers','Darcy'] if not j else ['',''])
        a.tick_params(axis='y',length=0)
        a.tick_params(axis='x',labelsize=5.3)
        a.spines['left'].set_visible(False)
        dash(a,True)
        for i,task in enumerate(TASKS):
            v=means[task,'solution',.30][k]-means[task,'input',.30][k]
            interval_axis(a,v,i,TEAL,'o')
        a.margins(x=.105)
        ticks=[[-.08,-.04,0],[-.05,0,.1],[-.1,0,.1],[-.2,0,.1],[0,2,4]][j]
        if k=='update_variance':
            a.set_xscale('asinh',linear_width=.002)
            a.set_xlim(-.31,.205)
            a.minorticks_off()
            ticks=[-.2,-.01,0,.01,.1]
        a.set_xticks(ticks,[f'{v:g}'.replace('-','−') for v in ticks])
    p.rows.append(row)

def fig3():
    p=Plate(3,152)
    means=fixed_data()
    example(p)
    paired_grid(p,means)
    decomposition(p,means)
    differential(p,means)
    p.save()

def benchmarks():
    d=pd.read_csv(SD/'Figure_4/abcde_runs.csv').set_index(['task','seed','arm'])
    idx=pd.MultiIndex.from_product([list(TASK),SEEDS,CON],names=d.index.names)
    assert len(d)==len(idx)==175 and d.index.is_unique
    d=d.loc[idx].copy()
    for col in ['V_g','update_variance','best_val_pp','last_pp']:
        d['delta_'+col]=d[col]-d.xs('iid',level='arm')[col].reindex(idx.droplevel('arm')).values
    d['gap']=d.last_pp-d.best_val_pp
    assert np.isfinite(d[['solution_bin_w1','parameter_deviation','V_g','update_variance',
        'best_val_pp','last_pp','best_round']]).all().all()
    assert np.allclose(d.V_g, d.V_mix+d.V_res+d.V_cross, atol=1e-8)
    return d

def signs(p,d):
    p.letter(1.6,3.3,'a')
    p.txt(18.7,4,'α = 0.01 vs IID',5.85)
    p.txt(168,4,'Higher',5.85)
    rows=['Gradient disagreement','Update variance','Test error']
    q=d.xs(CON[-1],level='arm')
    for j,name in enumerate(TASK.values()):
        p.txt(32.0+18.25*(j+.5),4,name,5.44)
    for i,col in enumerate(['V_g','update_variance','best_val_pp']):
        y=8.75+i*4.3
        p.txt(30.65,y,rows[i],5.8,'right')
        total=0
        row=[]
        for j,task in enumerate(TASK):
            v=q.loc[task,'delta_'+col].loc[SEEDS].to_numpy()
            assert len(v)==5 and not (v==0).any()
            name=f'sign{i}{j}'
            row.append(name)
            a=p.ax(name,32.0+j*18.25+1.9,y-1.8,14.45,3.6)
            a.set(xlim=(-.6,4.6),ylim=(-1,1))
            a.set_axis_off()
            for pos,c,mark in [(True,ORANGE,'^'),(False,BLUE,'v')]:
                ix=np.flatnonzero((v>0)==pos)
                a.scatter(ix,np.zeros(len(ix)),s=16,marker=mark,color=c,lw=0)
            total+=(v>0).sum()
        p.rows.append(row)
        assert total==[35,34,28][i]
        p.txt(168,y,f'{total}/35',6.35,color=INK)
    p.cols.extend([list(g) for g in zip(*p.rows)])

def taskrows(a,labels=False):
    a.set(ylim=(6.5,-.5),yticks=np.arange(7),yticklabels=list(TASK.values()) if labels else ['']*7)
    a.tick_params(axis='y',length=0,pad=2.3,labelsize=5.88)

def geometry_and_scores(p,d):
    top,h=33,43.4
    p.letter(1.6,23.1,'b')
    p.letter(85.9,23.1,'c')
    p.legend(51.35,23.55,[Patch(fc=c,label=f'α = {v:g}') for v,c in zip(AL,BARS)])
    p.txt(136.3,23.55,'Δ test error (pp)',6.2)
    bars=[]
    for j,(metric,title,ticks) in enumerate([
          ('solution_bin_w1','Solution\ndistance',[0,1,2]),
          ('V_g','Gradient\ndisagreement',[0,.5,1]),
          ('parameter_deviation','Parameter\ndeviation',[0,.75,1.5])]):
        x=22+j*20.45
        name='bar'+str(j)
        bars.append(name)
        a=p.ax(name,x,top,17.8,h)
        p.txt(x+8.9,28.58,title,5.93)
        taskrows(a,j==0)
        for z,(cond,c) in enumerate(zip(CON[1:],BARS)):
            vals=d.xs(cond,level='arm')[metric].unstack().loc[list(TASK),SEEDS]
            assert (vals>=0).all().all()
            ctr=np.arange(7)+(z-1.5)*.198
            a.barh(ctr,vals.mean(axis=1),height=.173,lw=0,color=c)
        a.set_xticks(ticks,[f'{v:g}' for v in ticks])
        a.set_xlim(0,ticks[-1]*1.065)
        a.tick_params(labelsize=5.65,axis='x')
    p.rows.append(bars)
    limit=float(np.ceil(d.delta_best_val_pp.abs().max()))
    norm=AsinhNorm(linear_width=.009,vmin=-limit,vmax=limit)
    ramp=LinearSegmentedColormap.from_list('blue_apricot',
        ['#305E8A','#729DC3','#BDD4E6','#F3F2EF','#F0D4C2','#DCA381','#AA6A48'])
    maps=[]
    for j,cond in enumerate(CON[1:]):
        x=95+j*20.9
        name='error'+str(j)
        maps.append(name)
        table=d.xs(cond,level='arm').delta_best_val_pp.unstack().loc[list(TASK),SEEDS]
        a=p.ax(name,x,top,11.7,h)
        im=a.imshow(table,aspect='auto',interpolation='nearest',norm=norm,cmap=ramp)
        a.set_xticks(np.arange(6)-.5,minor=True)
        a.set_yticks(np.arange(8)-.5,minor=True)
        a.grid(which='minor',color='white',lw=.36)
        a.tick_params(which='both',bottom=False,left=False,labelbottom=False,labelleft=False)
        for sp in a.spines.values():
            sp.set_visible(False)
        p.txt(x+10,28.58,f'α = {AL[j]:g}',6.0)
        for i,value in enumerate(table.mean(axis=1)):
            v=f'{value:.3f}' if abs(value)<.02 else f'{value:.2f}'
            p.txt(x+16.2,top+(i+.5)*h/7,v.replace('-','−'),5.7)
    p.rows.append(maps)
    cb=p.fig.colorbar(im,cax=p.ax('scale',89.1,top,1.64,h),orientation='vertical')
    cb.ax.yaxis.set_ticks_position('left')
    cb.set_ticks([-limit,-1,-.01,0,.01,1,limit],labels=[f'−{limit:g}','−1','−.01','0','.01','1',f'{limit:g}'])
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=1.25,pad=1,labelsize=5.25)

def identity_panels(p,d):
    p.letter(1.6,83.85,'d')
    side=17.95
    for i,(task,name) in enumerate(TASK.items()):
        x=11.8+(i%4)*26.45
        y=88.05+(i//4)*26.9
        a=p.ax('pair'+str(i),x,y,side,side)
        a.spines['left'].set_visible(True)
        e=d.loc[task].best_val_pp.unstack().loc[SEEDS,CON]
        mn,mx=e.values.min(),e.values.max()
        pad=.13*(mx-mn)
        lim=[mn-pad,mx+pad]
        a.plot(lim,lim,ls='--',lw=.64,color='#91999C',zorder=1)
        for j,cond in enumerate(CON[1:]):
            a.scatter(e.iid,e[cond],s=[19,15,12,7][j],fc='none' if j<3 else COLORS[j],
                      ec=COLORS[j],marker=MARKS[j],lw=.62,zorder=3+j)
        a.set(xlim=lim,ylim=lim,aspect='equal')
        ticks=MaxNLocator(2,min_n_ticks=2).tick_values(*lim)
        ticks=ticks[(ticks>=lim[0])&(ticks<=lim[1])]
        if len(ticks)<2:
            ticks=np.linspace(mn,mx,2)
        a.set_xticks(ticks,[f'{v:.3g}' for v in ticks])
        a.set_yticks(ticks,[f'{v:.3g}' for v in ticks])
        a.tick_params(labelsize=5.35,length=1.85,pad=1.1)
        p.txt(x+side/2,y-3.45,name,5.95)
    p.rows.extend([['pair'+str(k) for k in range(n,min(n+4,7))] for n in [0,4]])
    p.cols.extend([['pair'+str(k),'pair'+str(k+4)] for k in range(3)])
    p.txt(2.4,110.475,'Non-IID error (%)',6.25,rotation=90)
    p.txt(60.45,139.55,'IID error (%)',6.25)
    a=p.ax('legend',91.15,114.95,side,side)
    a.set_axis_off()
    a.legend(handles=[key(f'α = {v:g}',c,m,3.35,j<3) for j,(v,c,m) in enumerate(zip(AL,COLORS,MARKS))]
        +[Line2D([],[],ls='--',lw=.67,color='#91999C',label='Equal error')],
        loc='center',fontsize=5.65,handlelength=1.22,labelspacing=.32)

def checkpoints(p,d):
    p.letter(112,83.85,'e')
    orders=['iid',CON[-1]]
    delta=d.gap.groupby(['task','arm']).mean().unstack().loc[list(TASK),orders]
    med=d.best_round.groupby(['task','arm']).median().unstack().loc[list(TASK),orders]
    a=p.ax('gap',136.2,90.6,20.9,42.3)
    b=p.ax('round',161.7,90.6,15.45,42.3)
    p.rows.append(['gap','round'])
    taskrows(a,True)
    taskrows(b)
    p.txt(146.65,84.6,'Last − selected (pp)',5.95)
    p.txt(169.425,84.6,'Selected round',5.95)
    cap=abs(delta.to_numpy()).max()
    cmap=LinearSegmentedColormap.from_list('checkpoint',['#4889A9','#EAF0EF','#E29A6C'])
    a.imshow(delta,aspect='auto',interpolation='nearest',norm=AsinhNorm(linear_width=.005,vmin=-cap,vmax=cap),cmap=cmap)
    a.set_xticks([0,1],['IID','α = 0.01'])
    a.xaxis.tick_top()
    a.tick_params(axis='x',length=0,pad=2,labelsize=5.6)
    for sp in a.spines.values():
        sp.set_visible(False)
    for (i,j),v in np.ndenumerate(delta.to_numpy()):
        label=('0' if v==0 else f'{v:+.5f}' if abs(v)<.0005 else f'{v:+.3f}' if abs(v)<.1 else f'{v:+.2f}')
        a.text(j,i,label.replace('-','−'),ha='center',va='center',size=5.25)
    styles=[('IID','o','#485860'),('α = 0.01','D',COLORS[-1])]
    for j,(_,marker,c) in enumerate(styles):
        y=np.arange(7)+(j-.5)*.29
        b.hlines(y,0,med.iloc[:,j],lw=.85,color=c)
        b.scatter(med.iloc[:,j],y,marker=marker,s=9,c=c)
    b.set(xlim=(-65,1070),xticks=[0,1000])
    handles=[Line2D([],[],marker=m,ms=3,lw=.9,color=c,label=n) for n,m,c in styles]
    b.legend(handles=handles,loc='center',bbox_to_anchor=(.5,-6.65/42.3),ncol=2,
             fontsize=5.35,handlelength=.92,columnspacing=.55,handletextpad=.26)

def fig4():
    p=Plate(4,143)
    d=benchmarks()
    signs(p,d)
    geometry_and_scores(p,d)
    identity_panels(p,d)
    checkpoints(p,d)
    p.save()

if __name__=='__main__':
    fig3()
    fig4()
