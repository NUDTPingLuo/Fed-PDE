"""Rebuild the two stand-alone review plates from published measurements."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, to_rgb

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output/main_figures'
SD = Path(os.environ.get('FED_PDE_SOURCE_DATA', ROOT / 'source_data'))
plt.style.use(ROOT/'tools/skills/fed-pde-figure-style/assets/fed-pde.mplstyle')
plt.rcParams['font.family']='sans-serif'
plt.rcParams['font.sans-serif']=['DejaVu Sans','Arial','Liberation Sans']
plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':6.4,'xtick.labelsize':5.9,
 'ytick.labelsize':5.9,'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':1.7,
 'ytick.major.pad':1.7,'xtick.major.width':.55,'ytick.major.width':.55,'axes.labelpad':1.8})
BLUE,ORANGE,TEAL,GREY,INK,ZERO='#0072B2','#D55E00','#157A76','#56646D','#252525','#99a5aa'
BINS=['#347AAA','#D18C3C','#408F83','#996E9B','#617F9E','#B0A545','#7763A1','#BD746B','#5794A3','#82944F']
FAMILY=[BLUE,ORANGE,'#008C72','#B83E83','#78838D']
SIGNED=LinearSegmentedColormap.from_list('velocity',['#00426A',BLUE,'#A2CFE3','#FAFAFA','#F2C5A4',ORANGE,'#883900'])
TARGETS=[.05,.15,.30]
METHODS={'input':(BLUE,'s','Input bins'),'solution':(ORANGE,'D','Solution bins'),
         'coarse_resistance':(TEAL,'^','Darcy proxy')}
T95=t.ppf(.975,4)

def read(n,f):
    return pd.read_csv(SD/f'Figure_{n}/{f}.csv')

def tint(c,f):
    return (1-f)+f*np.array(to_rgb(c))

def key(name,col,m):
    return Line2D([],[],ls='none',marker=m,ms=3.4,color=col,label=name)

def ci(x):
    x=np.asarray(x)
    assert len(x)==5 and np.isfinite(x).all()
    return x.mean(),T95*x.std(ddof=1)/np.sqrt(5)

class Plate:
    def __init__(self,n,h):
        self.name=f'Fig{n}'
        self.h=h
        self.fig=plt.figure(figsize=(180/25.4,h/25.4),dpi=300)
        self.axes={}
        self.rows=[]
        self.cols=[]
        self.letters={}
    def ax(self,id,x,y,w,h):
        assert id not in self.axes
        a=self.fig.add_axes([x/180,1-(y+h)/self.h,w/180,h/self.h])
        self.axes[id]=a
        return a
    def text(self,x,y,s,sz=6.4,ha='center',**kw):
        return self.fig.text(x/180,1-y/self.h,s,fontsize=sz,ha=ha,va='center',
                             rotation_mode='anchor',**kw)
    def letter(self,x,y,s):
        self.letters[s]=self.text(x,y,s,9,'left',weight='bold')
    def legend(self,x,y,keys):
        return self.fig.legend(handles=keys,loc='center',bbox_to_anchor=(x/180,1-y/self.h),
              ncol=len(keys),fontsize=6.05,handletextpad=.38,handlelength=1,columnspacing=1.15)
    def arrow(self,x,y,xx,yy=None):
        self.fig.add_artist(FancyArrowPatch((x/180,1-y/self.h),(xx/180,1-(y if yy is None else yy)/self.h),
             transform=self.fig.transFigure,arrowstyle='simple,tail_width=.12,head_width=.52,head_length=.6',
             mutation_scale=8,shrinkA=0,shrinkB=0,lw=0,facecolor='#526b77'))
    def tile(self,id,x,y,w,z,cmap,lo,hi):
        assert np.isfinite(z).all() and lo<=z.min() and hi>=z.max() and hi>lo
        a=self.ax(id,x,y,w,w)
        a.imshow(z,origin='lower',cmap=cmap,vmin=lo,vmax=hi,interpolation='nearest')
        a.set_axis_off()
        return a
    def scale(self,x,y,h,maximum):
        a=self.fig.add_axes([x/180,1-(y+h)/self.h,1.15/180,h/self.h])
        a.imshow(np.linspace(0,1,256)[:,None],cmap='viridis',origin='lower',aspect='auto')
        a.set_axis_off()
        self.text(x+.575,y-1.95,f'{maximum:.2f}',5.9)
        self.text(x+.575,y+h+1.95,'0',5.9)
    def grid(self,rows):
        self.rows.extend(rows)
        self.cols.extend([list(z) for z in zip(*rows)])
    def save(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(OUT / (self.name.lower() + '.pdf'), dpi=600)
        plt.close(self.fig)

def tiles(p,fields,n,x,y,size,gap,dy,number=False):
    lim=np.abs(fields).max()
    names=[]
    for j,z in enumerate(fields):
        i=j//5
        left=x+j%5*(size+gap)
        top=y+i*dy
        name=n+str(j)
        a=p.tile(name,left,top,size,z,SIGNED,-lim,lim)
        a.plot([0,1],[1.061,1.061],transform=a.transAxes,lw=1.25,c=BINS[j],clip_on=False)
        if number:
            p.text(left+size/2,top+size+1.65,str(j+1),5.9)
        names.append(name)
    p.grid([names[:5],names[5:]])

def maps(p,f):
    p.letter(1.4,3.1,'a')
    p.text(28.6,3.8,'SD across client means',6.25)
    z=f['maps']
    for i,(cx,title,cap) in enumerate([(16.5,'Permeability',.22),(39,'Pressure',.82)]):
        p.text(cx,9.1,title)
        for k,y in enumerate([13,31.2]):
            a=p.tile(f'map{i}{k}',cx-8.25,y,16.5,z[2*i+k].T,'viridis',0,cap)
            frame='#9DBDCE' if i==0 else ['#E9B58B','#88451F'][k]
            a.add_patch(Rectangle((-.043,-.043),1.086,1.086,fc='none',ec=frame,lw=1.12,
                                  clip_on=False,transform=a.transAxes))
        p.scale(cx+10,13,34.7,cap)
        v=z[2*i:2*i+2].mean(axis=(1,2))
        p.text(cx,51.8,f'{v[0]:.3f} → {v[1]:.3f}',5.95)
    p.text(6.95,21.25,'Low',6.05,'right')
    p.text(6.95,39.45,'High',6.05,'right')
    p.grid([['map00','map10'],['map01','map11']])
    p.legend(73.5,3.8,[key('Input',BLUE,'s'),key('Pressure',ORANGE,'D')])
    d=read(1,'a_distances').set_index(['seed','arm'])
    diff=d.xs('high',level=1)-d.xs('low',level=1)
    assert len(diff)==5 and (diff.full_input_w1.abs()<=.01).all()
    a=p.ax('match',62.2,11.4,29,32.7)
    p.text(59.1,8.9,'Seed',5.9,color=GREY)
    a.axvline(0,color=ZERO,lw=.6,ls=(0,(1.5,2)))
    a.axhline(.65,color='#D5DEDF',lw=.45)
    for j,(u,v) in enumerate(np.r_[diff.values,diff.mean().values[None,:]]):
        agg=j==5
        y=5-j
        a.plot([u,v],[y,y],c='#296994' if agg else '#83B5CF',lw=1.35 if agg else .85)
        for val,col,mk in [(u,BLUE,'s'),(v,ORANGE,'D')]:
            a.plot(val,y,marker=mk,ms=3.95 if agg else 3.25,mew=.82,mec=col,
                   mfc=col if agg else 'white',zorder=3)
    a.set(xlim=(-.04,.55),ylim=(-.5,5.45),xticks=[0,.25,.50],xlabel='ΔW₁ (High − Low)')
    a.set_yticks(range(5,-1,-1),[*map(str,diff.index),'Mean'])
    a.tick_params(axis='y',length=0)
    a.spines['left'].set_visible(False)

def invariant(p):
    p.letter(95.2,3.1,'b')
    p.text(114.7,3.8,'Darcy inputs (κ, f)')
    p.text(159.2,3.8,'Pressure p')
    p.legend(114.7,8.25,[key('0.5×',GREY,'^'),key('2×',GREY,'s')])
    p.text(159.2,8.25,'p(cκ, cf) = p(κ, f),   c > 0',6.25)
    df=read(1,'b_projection').sort_values(['base_case','scale'])
    assert len(df)==400 and df.base_case.nunique()==200
    assert (df.groupby('base_case')[['pressure_pc1','pressure_pc2']].nunique()==1).all().all()
    for i,(x,role) in enumerate([(96.5,'input'),(141,'pressure')]):
        a=p.ax(role,x,11.3,36.5,18.6)
        a.set_axis_off()
        data=df if i==0 else df[df.scale==.5]
        xy=data[[role+'_pc1',role+'_pc2']].to_numpy()
        for f,col in enumerate(FAMILY):
            for sc,mk in ([(.5,'^'),(2.,'s')] if not i else [(.5,'o')]):
                use=(data.source_family==f)&(data.scale==sc)
                a.scatter(*xy[use].T,s=5.9 if not i else 6.8,marker=mk,color=col,alpha=.78,lw=0)
        if not i:
            a.plot(*xy[:2].T,color=INK,lw=.72)
        for k,mk in enumerate(['o'] if i else ['^','s']):
            a.scatter(*xy[k],s=37,marker=mk,ec=INK,fc='none',lw=.95,zorder=5)
        a.margins(.038,.065)
    p.rows.append(['input','pressure'])
    p.arrow(133.9,20.6,139.9)
    b=np.load(SD/'Figure_1/b_highlighted_fields.npz')
    for j,(cx,title,field) in enumerate([(114.7,'Permeability κ','permeability'),(135.4,'Source f','source')]):
        p.text(cx,33.5,title,6.15)
        assert np.allclose(4*b[field][0], b[field][1])
        hi=b[field].max()
        for k,top in enumerate([36.2,45.45]):
            p.tile(f'pair{j}{k}',cx-4.18,top,8.36,b[field][k].T,
                   'viridis' if not j else 'RdBu_r',-hi if j else 0,hi)
    p.grid([['pair00','pair10'],['pair01','pair11']])
    for top,label in [(40.38,'0.5×'),(49.63,'2×')]:
        p.text(106.8,top,label,6.1,'right')
        p.arrow(142.3,top,152.1,45+(top-45)*.27)
    p.text(161,33.5,'Shared pressure',6.15)
    p.tile('shared',154.5,38.5,13,b['pressure'].T,'viridis',0,b['pressure'].max())
    return {arm: {'scale_high_counts': g['double'].to_numpy(),
                  'family_counts': g[[f'family_{k}' for k in range(5)]].to_numpy()}
            for arm, g in read(1, 'd_clients').query('seed == 0').sort_values('client').groupby('arm')}

def allocation(p,f):
    p.letter(1.4,59.75,'c')
    p.text(23.8,60.6,'Partition by solution?',6.25,color='#1A6287',
           bbox=dict(boxstyle='round,pad=.25,rounding_size=.48',fc='#F4F9FC',ec='#6594AE',lw=.6))
    p.text(60.5,60.6,'Allocation (α = 0.1)',6.4)
    tiles(p,f['representatives'].transpose(0,2,1),'bin',4.4,66.5,7.3,.56,11.8,True)
    p.arrow(44.35,77.5,47.25)
    d=read(1,'c_allocation')
    table=d.pivot(index='bin',columns='client',values='samples').values
    frac=d.pivot(index='bin',columns='client',values='share_of_bin').values
    assert table.sum()==800 and table[7,2]==83 and table[:,2].sum()==155
    assert np.allclose(table/table.sum(axis=1)[:,None],frac)
    a=p.ax('allocation',48.25,65.2,25.6,24.6)
    a.set(xlim=(-1,9.5),ylim=(9.5,-.5))
    a.set_axis_off()
    for k,col in enumerate(BINS):
        a.add_patch(Rectangle((-1,k-.43),.35,.86,color=col,lw=0))
        for i,v in enumerate(frac[k]):
            a.add_patch(Rectangle((i-.436,k-.436),.872,.872,facecolor=tint(col,v),ec='#CFDAE1',lw=.27))
    for j,(x,w,label) in enumerate([(10.3,28.4,'Burgers bin'),(49.45,24.4,'Client')]):
        a=p.ax('samples'+str(j),x,93.3,w,16.7)
        if j==0:
            a.bar(np.arange(10),table.sum(axis=1),color=BINS,width=.82)
            a.set_ylabel('Samples')
        else:
            bottom=np.zeros(10)
            for k,col in enumerate(BINS):
                a.bar(np.arange(10),table[k],bottom=bottom,width=.82,color=col)
                bottom+=table[k]
            assert np.array_equal(bottom,table.sum(axis=0))
        a.axhline(80,lw=.6,c=GREY,ls='--')
        a.set(xlim=(-.5,9.5),ylim=(0,165),yticks=[0,80,160],xlabel=label)
        a.set_xticks([0,4,9],['1','5','10'])
    p.rows.append(['samples0','samples1'])

def dual(p,groups):
    p.letter(79,59.75,'d')
    p.text(96.4,67.4,'Input scale',6.15,'right')
    p.text(96.4,75.7,'Source family',6.15,'right')
    for k,arm in enumerate('ABCD'):
        x=98.3+k*20.6
        hi=np.array(groups[arm]['scale_high_counts'])
        shares=np.array(groups[arm]['family_counts'])
        assert shares.shape==(10,5) and (shares.sum(1)==40).all() and (shares.sum(0)==80).all()
        assert np.array_equal(hi, np.tile([0,40],5) if k%2 else np.repeat(20,10))
        p.text(x+8.7,60.6,arm,6.7)
        for r,(mat,cols) in enumerate([(np.c_[40-hi,hi],['#D4E4EA','#556F80']),(shares,FAMILY)]):
            a=p.ax('design'+arm+str(r),x,64+r*8.3,17.4,6.8)
            a.set_axis_off()
            a.set(xlim=(-.5,9.5),ylim=(0,40))
            for col,b,v in zip(cols,mat.cumsum(1).T,mat.T):
                a.bar(np.arange(10),v,width=.82,bottom=b-v,color=col,lw=0)
    p.grid([['design'+k+str(i) for k in 'ABCD'] for i in range(2)])
    p.legend(130.5,83.1,[key('B − A',BLUE,'s'),key('D − C',ORANGE,'D')])
    d=read(3,'c_dual').set_index(['arm','seed'])
    assert len(d)==20
    cols=['raw_input_w1','canonical_input_w1','pressure_w1','archived_update','last_pp']
    for j,(x,w,title,keys,labels,hi) in enumerate([
        (86.7,38,'ΔW₁',cols[:3],['Raw','Canon.','Pressure'],.52),
        (134.1,17,'Δ update variance',cols[3:4],[],.75),
        (160.5,17,'Δ test error (pp)',cols[4:],[],.64)]):
        p.text(x+w/2,87.95,title,6.05)
        a=p.ax('contrast'+str(j),x,93.3,w,16.7)
        a.set(ylim=(-.065*hi,hi),xlim=(-.5,len(keys)-.5),yticks=[[0,.2,.4],[0,.3,.6],[0,.3,.6]][j])
        a.axhline(0,c=ZERO,ls='--',lw=.52)
        for i,(one,two,color,mk) in enumerate([('B','A',BLUE,'s'),('D','C',ORANGE,'D')]):
            delta=d.loc[one]-d.loc[two]
            assert (delta[cols[1:3]].abs()<1.e-10).all().all()
            for g,field in enumerate(keys):
                v=delta[field].values
                mean,half=ci(v)
                assert max(v.max(),mean+half)<hi and min(v.min(),mean-half)>-.065*hi
                ctr=g+(i-.5)*.42
                a.bar(ctr,mean,.35,color=tint(color,.32),lw=0)
                a.scatter(ctr+np.linspace(-.15,.15,5),v,s=4.3,facecolors='white',edgecolors=color,lw=.46,zorder=2)
                a.errorbar(ctr,mean,yerr=half,fmt=mk,ms=3,mew=.7,lw=.8,color=color,capsize=1.8,zorder=4)
        a.set_xticks(range(3) if labels else [.0],labels or [['Five steps'],['Round 1,000']][j-1])
        a.tick_params(axis='x',length=0,pad=3)
    p.rows.extend([['samples1','contrast0'],['contrast0','contrast1'],['contrast1','contrast2']])

def fig1():
    p=Plate(1,119.7)
    fields=np.load(SD/'Figure_1/ac_fields.npz')
    maps(p,fields)
    groups=invariant(p)
    allocation(p,fields)
    dual(p,groups)
    p.save()


def demo(p,f,cal,ev):
    p.letter(1.4,3.1,'a')
    for x,tit in [(20.0,'Burgers velocity'),(59.6,'Target shift 0.30'),(95,'Held-out clients'),
                  (127.45,'Client-pair W₁'),(163.4,'Five held-out pools')]:
        p.text(x,3.8,tit)
    tiles(p,f['reference_bins'],'ref',1.5,8.8,7,.5,9.65)
    for x,xx in [(39.85,45.15),(74.15,79.45),(111.1,116.4)]:
        p.arrow(x,16.9,xx)
    def sub(tab):
        return tab[(tab.method=='solution')&(tab.task=='burgers')]
    ed=sub(ev)
    ed=ed[ed.target==.30]
    sample=ed[(ed.seed==0)&(ed.rep==0)].iloc[0]
    sweep=sub(cal)
    m=sweep[sweep.seed==0].groupby('alpha').excess.mean()
    alpha=(m-.30).abs().idxmin()
    assert np.isclose(sample.alpha,alpha)
    a=p.ax('demo',46.5,8.25,26.2,15.1)
    a.set_xscale('log')
    a.set(xlim=(13,.0076),ylim=(-.04,.35))
    a.set_axis_off()
    a.axhline(.30,ls=(0,(2.5,2.5)),lw=.68,c=GREY)
    a.plot(m.index,m.values,'o-',c='#738E9D',ms=2.35,lw=.95)
    a.plot(alpha,m[alpha],marker='D',ms=4.5,c=ORANGE)
    p.text(47.5,24.7,'10',5.9)
    p.text(71.7,24.7,'0.01',5.9)
    p.text(59.6,24.7,f'α = {alpha:.4f}',6.05,color='#A74600')
    counts=read(2,'a_counts').pivot(index='client',columns='bin',values='samples')
    assert (counts.sum(axis=1)==40).all() and counts.shape==(10,10)
    a=p.ax('mix',81,8.25,28,17.35)
    bottom=np.zeros(10)
    for j,col in enumerate(BINS):
        v=counts.values[:,j]
        a.bar(np.arange(10),v,width=.9,bottom=bottom,color=col,lw=0)
        bottom+=v
    a.set(xlim=(-.5,9.5),ylim=(0,40))
    a.set_axis_off()
    pairs=read(2,'a_pair_distances')
    mat=np.zeros((10,10))
    mat[pairs.client_1-1,pairs.client_2-1]=pairs.solution_w1
    mat+=mat.T.copy()
    assert np.count_nonzero(mat)==90 and np.isclose(mat.sum()/90,sample.solution_w1)
    p.tile('pairs',118.775,8.25,17.35,mat[::-1],'viridis',0,1.02)
    p.scale(137.65,9.45,14.95,1.02)
    p.rows.extend([['mix','pairs'],['pairs','pools']])
    p.text(20,29.3,'10 solution bins',6.05)
    p.text(59.6,29.3,f'Calibration mean {m[alpha]:.3f}',6.05)
    p.text(95,29.3,'40 samples each',6.05)
    p.text(127.45,29.3,f'Example shift {sample.solution_shift:.3f}',6.05)
    a=p.ax('pools',150.2,8.25,26.4,17.35)
    a.set(xlim=(-.5,4.5),ylim=(.13,.336),yticks=[.15,.30],xticks=[])
    a.axhline(.30,color=GREY,ls=(0,(2.5,2.5)),lw=.68)
    samples=ed.pivot(index='seed',columns='rep',values='solution_shift').to_numpy()
    assert samples.shape==(5,3) and np.isclose(sample.solution_shift,samples[0,0])
    for i,group in enumerate(samples):
        a.scatter(i+np.array([-.245,0,.245]),group,ec=ORANGE,fc='white',lw=.48,s=5,zorder=3)
        a.plot(i,group.mean(),marker='D',ms=2.65,mew=.6,c=ORANGE,zorder=4)
    a.plot(-.245,samples[0,0],marker='o',ms=4.35,mfc='none',mew=.62,mec=INK,zorder=4)
    p.text(163.4,29.3,f'Overall mean {samples.mean():.3f}',6.05)

def comparison(p,f,cal,ev):
    p.letter(1.4,36.5,'b')
    p.letter(74.3,36.5,'c')
    p.legend(38.25,37.3,[key(l,c,m) for c,m,l in METHODS.values()])
    for x,title in [(101.8,'Held-out response shift'),(154.0,'Held-out input shift')]:
        p.text(x,37.3,title)
    for k,(task,y) in enumerate([('burgers',42.1),('darcy',74.35)]):
        p.text(3.3,y+14.25,['Burgers velocity','Darcy pressure'][k],rotation=90)
        z=f[task]
        limit=np.abs(z).max()
        for i,arr in enumerate(z):
            p.tile(f'solution{k}{i}',7.0,y+i*9.65,9.2,arr,SIGNED if not k else 'viridis',
                   -limit if not k else 0,limit)
        p.cols.append([f'solution{k}{i}' for i in range(3)])
        a=p.ax(f'sweep{k}',29.2,y,39.5,28.5)
        a.set_xscale('log')
        a.set(xlim=(11.8,.0085),ylim=(-.044,.50),yticks=[0,.15,.30,.45],ylabel='Calibration shift')
        a.set_xticks([10,1,.1,.01],['10','1','0.1','0.01'])
        a.minorticks_off()
        a.axhline(0,ls=':',lw=.5,c=ZERO,zorder=0)
        allm=list(METHODS)[:2+k]
        for m in allm:
            col,mk,_=METHODS[m]
            q=cal[(cal.task==task)&(cal.method==m)]
            v=q.groupby(['alpha','seed']).excess.mean().unstack().sort_index()
            assert v.shape==(13,5) and v.index.min()>0
            mu=v.mean(axis=1).values
            err=T95*v.sem(axis=1).values
            a.fill_between(v.index,mu-err,mu+err,color=col,alpha=.12,lw=0)
            a.plot(v.index,mu,marker=mk,ms=2.65,lw=.95,c=col,mew=.25)
        if not k:
            a.tick_params(labelbottom=False)
        else:
            a.set_xlabel('Dirichlet α')

        for j,col_id in enumerate(['solution_shift','input_shift']):
            x=[82.05,134.25][j]
            nm=f'target{k}{j}'
            a=p.ax(nm,x,y,39.5,28.5)
            a.set(xlim=(-.5,2.5),ylim=[(-.035,.39),(-.016,.18)][j],
                  yticks=[[0,.15,.30],[0,.08,.16]][j])
            a.set_xticks([0,1,2],['0.05','0.15','0.30'])
            a.axhline(0,ls=':',lw=.55,c=ZERO,zorder=0)
            for g,targ in enumerate(TARGETS):
                if not j:
                    a.hlines(targ,g-.42,g+.42,color=GREY,lw=.78,ls=(0,(2,1.7)),zorder=2)
                for i,m in enumerate(allm):
                    q=ev[(ev.task==task)&(ev.method==m)&(ev.target==targ)]
                    assert len(q)==15
                    pts=q.groupby('seed')[col_id].mean().values
                    mu,err=ci(pts)
                    lo,hi=a.get_ylim()
                    assert min(mu-err,min(pts))>lo and max(mu+err,max(pts))<hi
                    col,mk,_=METHODS[m]
                    mid=g+(i-(len(allm)-1)/2)*.265
                    a.bar(mid,mu,.235,color=tint(col,.32),lw=0)
                    a.scatter(mid+np.linspace(-.096,.096,5),pts,ec=col,fc='white',s=3.5,lw=.42,zorder=3)
                    a.errorbar(mid,mu,yerr=err,fmt=mk,ms=2.65,color=col,lw=.8,mew=.7,capsize=1.6,zorder=4)
            if not k:
                a.tick_params(labelbottom=False)
            else:
                a.set_xlabel('Target response shift')
        p.rows.extend([[f'sweep{k}',f'target{k}0'],[f'target{k}0',f'target{k}1']])
    for s in ['sweep{}','target{}0','target{}1']:
        p.cols.append([s.format(0),s.format(1)])
    for i in range(3):
        p.cols.append(['solution0'+str(i),'solution1'+str(i)])

def baselines(p,ev):
    p.letter(1.4,115.15,'d')
    dat=read(3,'s7_allocations')
    checks=read(3,'s7_targeting').set_index(['task','first','second'])
    q=dat[dat.grid=='dense13']
    assert len(q)==675
    joint=ev.merge(q,on=['task','method','target','seed','rep'],validate='1:1')
    assert len(joint)==225 and np.allclose(joint.achieved,joint.solution_shift)
    assert np.array_equal(joint.hit,joint.within_tolerance)
    methods=['input','mean','energy','pca5','solution']
    labs=['Input','Mean','Mean square','PCA (5)','Full field']
    assert np.allclose(q.abs_error,(q.achieved-q.target).abs())
    assert np.array_equal(q.hit,(q.abs_error<=.05))
    mat=LinearSegmentedColormap.from_list('hits',['#F1F6F9','#A2CBDF','#256698'])
    for i,task in enumerate(['burgers','darcy']):
        off=i*90
        p.text(off+45.4,115.95,task.capitalize(),6.7)
        p.text(off+39,121.2,'MAE − full-field MAE',6.25)
        p.text(off+74,121.2,'Hits (of 15)',6.25)
        z=q[(q.task==task)&q.method.isin(methods)]
        assert (z.groupby(['method','target','seed']).size()==3).all()
        means=z.groupby(['seed','method']).abs_error.mean().unstack()
        a=p.ax('mae'+str(i),off+21.75,124.6,34.5,28.8)
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y',length=0,pad=3)
        a.set(xlim=(-.048,.096),ylim=(4.5,-.5),xticks=[-.04,0,.04,.08])
        a.set_yticks(range(5),labs)
        a.axvline(0,ls=':',c=ZERO,lw=.75)
        for j,m in enumerate(methods[:-1]):
            pts=(means[m]-means.solution).values
            mu,half=ci(pts)
            ref=checks.loc[(task,'dense13/'+m,'dense13/solution')]
            assert np.allclose([mu,mu-half,mu+half],ref[['mae_first_minus_second','ci95_low','ci95_high']].values)
            assert min(min(pts),mu-half)>-.048 and max(max(pts),mu+half)<.096
            a.errorbar(mu,j+.11,xerr=half,fmt='o',c=TEAL,ms=2.9,lw=.87,capsize=1.75,mew=.72)
            a.scatter(pts,j-.19+np.linspace(-.085,.085,5),ec=TEAL,lw=.45,s=4.7,fc='white')
        a.text(.035,4,'Reference',ha='center',va='center',color=GREY,fontsize=5.9)
        hit=z.groupby(['method','target']).hit.sum().unstack().loc[methods,TARGETS].values
        a=p.ax('hit'+str(i),off+60.3,124.6,27.4,28.8)
        a.pcolormesh(np.arange(4)-.5,np.arange(6)-.5,hit,cmap=mat,vmin=0,vmax=15,ec='white',lw=.8)
        a.set(ylim=(4.5,-.5),yticks=[],xlabel='Target shift')
        a.set_xticks([0,1,2],['0.05','0.15','0.30'])
        a.tick_params(length=0,pad=2.5)
        for sp in a.spines.values(): sp.set_visible(False)
        for (j,k),n in np.ndenumerate(hit):
            a.text(k,j,str(int(n)),color='white' if n>=12 else INK,ha='center',va='center',fontsize=6.35)
        p.rows.append(['mae'+str(i),'hit'+str(i)])
    p.rows.extend([['mae0','mae1'],['hit0','hit1']])

def fig2():
    p=Plate(2,163.3)
    arrays=np.load(SD/'Figure_2/ab_fields.npz')
    cal=read(2,'ab_calibration')
    ev=read(2,'bc_evaluation')
    assert len(cal)==975 and len(ev)==225
    demo(p,arrays,cal,ev)
    comparison(p,arrays,cal,ev)
    baselines(p,ev)
    p.save()

if __name__=='__main__':
    fig1()
    fig2()
