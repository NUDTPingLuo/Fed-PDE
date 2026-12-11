"""Fig. 3 proof: matched Burgers bridge first, canonical benchmark data below."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

from bridge_plot_data import ROOT, interval, read
from plot_fig3_training_v2 import AL, CON, MET, SEEDS, TASK, load

W, H = 180, 163
BLUE = '#376C98'
ORANGE = '#A95E3D'
GREY = '#59666E'
ZERO = '#849199'
RULE = '#DDE4E7'
BAR = ('#CBE2F1', '#94BEDA', '#5B98C4', '#2C689F')
COND = ('#527DA7', '#579B92', '#9884AC', '#C58253')
MARK = ('o', 's', '^', 'D')
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 7, 'text.color': '#262626', 'axes.labelcolor': '#262626',
    'xtick.color': '#58636A', 'ytick.color': '#58636A', 'axes.edgecolor': '#87949D',
    'axes.linewidth': .6, 'axes.spines.right': False, 'axes.spines.top': False,
    'axes.spines.left': False, 'legend.frameon': False, 'savefig.facecolor': 'white',
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
})


def load_benchmark(src=None):
    if src is None:
        geom, ckpt, _ = load()
        final = ckpt[ckpt.condition.isin(['iid', CON[-1]])].groupby(['task', 'condition']).agg(
            last_minus_selected_pp=('late_pp', 'mean'), median_selected_round=('selected', 'median'))
        err = None
    else:
        geom = pd.read_csv(src/'a_geometry.csv')
        ckpt = pd.read_csv(src/'bcd_checkpoints.csv')
        err = pd.read_csv(src/'b_paired_means.csv').set_index(['task', 'alpha']).mean_pp
        final = pd.read_csv(src/'d_checkpoint_summary.csv').set_index(['task', 'condition'])
    if len(geom) != 140 or len(ckpt) != 175:
        raise ValueError('Incomplete canonical benchmark data.')
    non = ckpt[ckpt.condition != 'iid']
    np.testing.assert_allclose(non.excess_pp, 100*(non.best-non.iid_best))
    for task in TASK:
        for a, c in zip(AL, CON[1:]):
            g = non[(non.task == task) & (non.condition == c)]
            assert len(g) == len(SEEDS)
            if err is not None:
                np.testing.assert_allclose(g.excess_pp.mean(), err.loc[task, a], atol=1e-12)
        for c in ('iid', CON[-1]):
            g = ckpt[(ckpt.task == task) & (ckpt.condition == c)]
            np.testing.assert_allclose(
                [g.late_pp.mean(), g.selected.median()], final.loc[(task, c)].to_numpy(), atol=1e-12)
    return geom, non, final


def draw_dual_bridge(fig, ax, txt, zero, x_ticks, bridge, fixed, tol, compact=False,
                     caption_first=False, grouped_spacing=False):
    """One shared row per protocol; all points are paired pool differences."""
    if not caption_first:
        txt(7.2, 4.8, 'Matched Burgers' if compact else 'Matched Burgers partitions (ν = 0.005)',
            size=7.4, ha='left')
    if not compact:
        txt(176, 4.8, 'Same 5 pools in both designs · 10 clients × 40 samples',
            ha='right', color=GREY, size=6.15)
    positions = (26, 81.5, 137) if caption_first else (26, 78.5, 131)
    if grouped_spacing:
        positions = (26, 90, 137)
    top, height, width = (9.5, 13.7, 39.5) if caption_first else (13.4, 12.25, 43)
    axes = [ax(x, top, width, height) for x in positions]
    grouped = (bridge, fixed)
    ys = (1.53, .31)
    ylims = (-.31, 2.16)
    xlims = [(-.021, .218), (-.012, .027), (-1.1, 2.15)]
    titles = (('Client-pair W₁', 'Five-step update variance', 'Selected test error (pp)') if compact
              else ('Client-pair distance (normalized W₁)', 'Five-step update variance',
                    'Validation-selected test error (pp)'))
    ticks = ([0, .1, .2], [-.01, 0, .01, .02], [-1, 0, 1, 2])
    for a, lim, title, ts in zip(axes, xlims, titles, ticks):
        a.set(xlim=lim, ylim=ylims, xticks=ts, yticks=[])
        a.set_title(title, fontsize=6.3, pad=3.5)
        a.axhline(.90, color=RULE, lw=.52, zorder=0)
        x_ticks(a)
    for mark, label in zip(ys, ('Original' if compact else 'Original\nbridge', 'Input bins\nα = 0.1')):
        row_center = top + height*(ylims[1]-(mark+.10))/(ylims[1]-ylims[0])
        txt(23.5, row_center, label, size=6.1, ha='right', color=GREY, linespacing=1.05)
    g = axes[0]
    g.add_patch(Rectangle((-tol, ylims[0]), 2*tol, ylims[1]-ylims[0],
                          fc='#E1EBF2', ec='none', zorder=-1))
    for a in axes:
        zero(a)
    for values, y, style in zip(grouped, ys, ('o', 's')):
        for col, color in ((1, BLUE), (2, ORANGE)):
            x = values[:, col]
            order = np.argsort(x, kind='stable')
            yp = y + np.linspace(-.07, .37, 5)
            g.scatter(x[order], yp, s=5.7, marker=style, ec=color, fc='white', lw=.52, zorder=3)
            g.scatter(x.mean(), y-.28, s=12, marker='D', c=color, linewidth=0, zorder=4)
        for i, a in zip((3, 4), axes[1:]):
            vals = values[:, i]
            m, l, r = interval(vals)
            a.scatter(vals, y + np.array([.24, .11, .32, .17, .25]),
                      marker=style, fc='white', ec=BLUE, s=9, lw=.65, zorder=3)
            a.errorbar(m, y-.24, xerr=[[m-l], [r-m]], fmt='D', color=BLUE, markersize=3.1,
                       capsize=1.6, elinewidth=.8, zorder=4)
    handles = [Line2D([], [], ls='none', marker='D', color=c, ms=3.1, label=label)
               for c,label in ((BLUE,'Input'), (ORANGE,'Response'))]
    if caption_first:
        gap = positions[1] - positions[0] - width
        key_offset = 8.0 if grouped_spacing else gap/2
        legend = g.legend(handles=handles, loc='center',
                          bbox_to_anchor=(1+key_offset/width, .5), ncol=1,
                          fontsize=5.8, handlelength=.59, handletextpad=.37,
                          borderpad=.12, borderaxespad=0, labelspacing=.54)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        key_box = legend.get_window_extent(renderer)
        left, right = (a.get_window_extent() for a in axes[:2])
        if not left.x1 < key_box.x0 < key_box.x1 < right.x0:
            raise ValueError('Input/Response legend extends outside the first gutter.')
    else:
        fig.legend(handles=handles, loc='center' if compact else 'center left',
                   bbox_to_anchor=(((positions[0]+width/2)/W if compact else .040), 1-31.4/H),
                   ncol=2, fontsize=5.8, handlelength=.6, handletextpad=.4, columnspacing=.8)
    if compact and not caption_first:
        txt((positions[1]+positions[2]+width)/2, 31.4, 'High − Low', size=6.15, color=GREY)
    elif not caption_first:
        txt(70, 31.4, 'Band: input tolerance (±0.01)', size=5.8, ha='right', color=GREY)
        txt(176.5, 31.4, 'High − Low · open marks: pools · diamonds: means · whiskers: paired 95% CI',
            size=5.8, ha='right', color=GREY)
    return axes


def draw_original_bridge(fig, ax, txt, zero, x_ticks, bridge, tol):
    txt(7.2, 4.8, 'Input-matched Burgers (ν = 0.005)', size=7.4, ha='left')
    txt(176, 4.8, '5 paired pools · 10 clients × 40 samples', ha='right', color=GREY)
    aa = [ax(x, 13.5, 43, 11.5) for x in (23.5, 77.5, 131.5)]
    g = aa[0]
    g.set(xlim=(-.021, .218), ylim=(-.5, 1.56), yticks=[1, 0],
          yticklabels=['Input', 'Response'], xticks=[0, .10, .20])
    g.tick_params(axis='y', length=0, labelsize=6, pad=2.4)
    g.add_patch(Rectangle((-tol, .59), 2*tol, .94, fc='#E1EBF2', ec='none'))
    zero(g)
    for j, color in ((1, BLUE), (2, ORANGE)):
        y = 2-j
        values = bridge[:, j]
        offsets = [-.18, -.02, .14, .30, .46] if j == 1 else [0, .16, .33, -.10, .23]
        g.scatter(values, y+np.array(offsets), s=6.3, fc='white', ec=color,
                  linewidth=.56, zorder=3)
        g.scatter(values.mean(), y-.36, s=13, marker='D', fc=color, ec='none', zorder=4)
    g.set_title('Client-pair distance (normalized W₁)', fontsize=6.3, pad=3.5)
    specs = [(3, 'Five-step update variance', (-.012, .027), [-.01, 0, .01, .02]),
             (4, 'Validation-selected test error (pp)', (-1.10, 2.15), [-1, 0, 1, 2])]
    for a, (i, title, lim, ticks) in zip(aa[1:], specs):
        vals = bridge[:, i]
        m, l, r = interval(vals)
        a.set(xlim=lim, ylim=(-.44, 1.24), xticks=ticks, yticks=[])
        a.set_title(title, fontsize=6.3, pad=3.5)
        zero(a)
        a.scatter(vals, [.75, .63, .87, .75, .63], fc='white', ec=BLUE, s=11,
                  linewidth=.7, zorder=3)
        a.errorbar(m, 0, xerr=[[m-l], [r-m]], fmt='D', color=BLUE, markersize=3.35,
                   capsize=1.7, elinewidth=.85, zorder=4)
    for a in aa:
        x_ticks(a)
    txt(7.2, 31, 'Blue band: input tolerance (±0.01)', size=6.1, ha='left', color=GREY)
    txt(115, 31, 'High − Low · circles: pools · diamonds: means · whiskers: paired 95% CI',
        color=GREY, size=6.1)
    return aa


def build(bridge, tol, geom, non, final, fixed=None, compact=False, caption_first=False,
          grouped_spacing=False):
    lower_lift = 13 if grouped_spacing else 10 if caption_first else 0
    plot_height = H-lower_lift
    fig = plt.figure(figsize=(W/25.4, plot_height/25.4))

    def upper_y(y):
        if not caption_first:
            return y
        return y-lower_lift if y >= 103 else y-7 if y >= 36 else y

    def ax(x, top, w, h):
        return fig.add_axes([x/W, 1-(upper_y(top)+h)/plot_height, w/W, h/plot_height])

    def txt(x, y, s, size=6.4, ha='center', **kwargs):
        return fig.text(x/W, 1-upper_y(y)/plot_height, s, va='center', ha=ha, size=size, **kwargs)

    def letter(x, y, s):
        txt(x, y, s, size=9, ha='left', weight='bold')

    def x_ticks(a, size=5.7):
        a.tick_params(axis='x', labelsize=size, length=2, pad=1.7)

    def rows(a, names=False):
        a.set(ylim=(6.5, -.5), yticks=np.arange(7),
              yticklabels=list(TASK.values()) if names else ['']*7)
        a.tick_params(axis='y', length=0, pad=2.4, labelsize=6)

    def zero(a):
        a.axvline(0, color=ZERO, lw=.6, ls=(0, (2, 2)), zorder=1)

    letter(2, 6.4 if caption_first else 4.8, 'a')
    aa = (draw_original_bridge(fig, ax, txt, zero, x_ticks, bridge, tol) if fixed is None
          else draw_dual_bridge(fig, ax, txt, zero, x_ticks, bridge, fixed, tol,
                                compact=compact, caption_first=caption_first,
                                grouped_spacing=grouped_spacing))

    # b and c share the same seven task rows.
    alpha_y = 40.1 if grouped_spacing else 37.7
    letter(2, alpha_y, 'b')
    letter(88.1, alpha_y, 'c')
    fig.legend(handles=[Patch(fc=c, label=f'α = {v:g}') for v, c in zip(AL, BAR)],
               loc='center', bbox_to_anchor=(.269, 1-upper_y(alpha_y)/plot_height), ncol=4,
               fontsize=5.9, handlelength=1.15, columnspacing=.9, handletextpad=.4)
    bars, maps = [], []
    for j, (m, title) in enumerate(zip(MET, (
            'Solution\ndistance', 'Initial gradient\ndisagreement', 'Final parameter\ndeviation'))):
        a = ax(21.8+j*20, 49.4, 17.9, 43.6)
        bars.append(a)
        rows(a, j == 0)
        for h, (alpha, color) in enumerate(zip(AL, BAR)):
            vs = geom[geom.severity_value==alpha].groupby('task')[m].mean().loc[list(TASK)]
            a.barh(np.arange(7)+(h-1.5)*.19, vs, height=.175, lw=0, color=color)
        a.set_title(title, size=6.15, pad=2.8)
        a.xaxis.set_major_locator(MaxNLocator(2))
        x_ticks(a)
    limit = float(np.ceil(non.excess_pp.abs().max()))
    norm = AsinhNorm(linear_width=.009, vmin=-limit, vmax=limit)
    ramp = LinearSegmentedColormap.from_list('blue_apricot',
        ['#305E8A','#729DC3','#BDD4E6','#F3F2EF','#F0D4C2','#DCA381','#AA6A48'])
    for j, (alpha, cond) in enumerate(zip(AL, CON[1:])):
        x = 95.3 + j*20.5
        table = non[non.condition==cond].pivot(index='task', columns='seed', values='excess_pp').loc[list(TASK), SEEDS]
        a = ax(x, 49.4, 11.9, 43.6)
        maps.append(a)
        im = a.imshow(table, aspect='auto', interpolation='nearest', norm=norm, cmap=ramp)
        a.set_xticks(np.arange(6)-.5, minor=True)
        a.set_yticks(np.arange(8)-.5, minor=True)
        a.grid(which='minor', color='white', linewidth=.35)
        a.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
        for sp in a.spines.values():
            sp.set_visible(False)
        txt(x+8.6, alpha_y, f'α = {alpha:g}', size=6.5)
        txt(x+6, 45.1, 'Seeds', size=5.7)
        txt(x+16.2, 45.1, 'Mean', size=5.7)
        for i, value in enumerate(table.mean(axis=1)):
            txt(x+16.2, 49.4+(i+.5)*43.6/7,
                f'{value:.3f}' if abs(value) < .02 else f'{value:.2f}', size=5.6)
    cb = fig.colorbar(im, cax=ax(88.9, 49.4, 1.58, 43.6), orientation='vertical')
    cb.ax.yaxis.set_ticks_position('left')
    cb.set_ticks([-limit, -1, -.01, 0, .01, 1, limit],
                 labels=[f'−{limit:g}', '−1', '−.01', '0', '.01', '1', f'{limit:g}'])
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=1.5, pad=1.15, labelsize=5.25)
    if not caption_first:
        txt(135.3, 98, 'Validation-selected test error: non-IID − IID (pp)', size=6.35)

    # d: absolute errors preserve the per-task identity scales.
    letter(2, 105.2, 'd')
    scat = []
    for i, (task, name) in enumerate(TASK.items()):
        a = ax(11.5+(i%4)*26.2, [111,137][i//4], 18.0, 18.0)
        a.spines['left'].set_visible(True)
        scat.append(a)
        v = non[non.task==task]
        mn, mx = 100*min(v.iid_best.min(), v.best.min()), 100*max(v.iid_best.max(), v.best.max())
        pad = (mx-mn)*.13
        lim = [mn-pad, mx+pad]
        a.plot(lim, lim, ls='--', lw=.66, color='#91999C', zorder=1)
        for j, cond in enumerate(CON[1:]):
            z = v[v.condition==cond]
            assert len(z)==5
            a.scatter(100*z.iid_best, 100*z.best, s=[20,15,12,7][j],
                      fc='none' if j<3 else COND[j], ec=COND[j],
                      marker=MARK[j], linewidth=.62, zorder=3+j)
        a.set(xlim=lim, ylim=lim, aspect='equal')
        ticks = MaxNLocator(2, min_n_ticks=2).tick_values(*lim)
        ticks = ticks[(ticks>=lim[0])&(ticks<=lim[1])]
        if len(ticks)<2:
            ticks = np.linspace(mn,mx,2)
        a.set_xticks(ticks, [f'{i:.3g}' for i in ticks])
        a.set_yticks(ticks, [f'{i:.3g}' for i in ticks])
        a.tick_params(labelsize=5.4, length=2, pad=1)
        a.set_title(name, size=6.0, pad=2.6)
    txt(2.2, 134.3, 'Non-IID test error (%)', size=6.15, rotation=90, rotation_mode='anchor')
    txt(59.8 if compact else 57.3, 161, 'IID test error (%)', size=6.15)
    key_bounds = (90.1, 137, 18, 18) if compact else (88.2, 135, 23, 20)
    key = ax(*key_bounds)
    key.set_axis_off()
    key.legend(handles=[Line2D([], [], ls='none', marker=m, ms=3.2, color=c,
                  markerfacecolor='none' if j<3 else c, label=f'α = {v:g}')
                 for j,(v,c,m) in enumerate(zip(AL,COND,MARK))]
               +[Line2D([], [], ls='--', lw=.67, color='#91999C', label='Equal error')],
               loc='center', fontsize=5.7, handlelength=1.25, labelspacing=.30)

    # e: checkpoint sensitivity, with paired plot areas aligned row by row.
    letter(113, 105.2, 'e')
    conds = ['iid', CON[-1]]
    delta = final.last_minus_selected_pp.unstack().loc[list(TASK), conds]
    med = final.median_selected_round.unstack().loc[list(TASK), conds]
    a, b = ax(136.1, 115, 20.4, 36.8), ax(160.7, 115, 16.1, 36.8)
    rows(a, True)
    rows(b)
    # Share the scatter-title baseline while keeping the right heading on two lines.
    fig.canvas.draw()
    ref_title = scat[0].title
    anchor = ref_title.get_transform().transform(ref_title.get_position())
    title_y = fig.transFigure.inverted().transform(anchor)[1]
    fig.text(146.3/W, title_y, 'Last − selected (pp)', ha='center', va='baseline', size=6.0)
    fig.text(168.8/W, title_y, 'Selected round', ha='center', va='baseline', size=6.0)
    fig.text(168.8/W, title_y-7/72/fig.get_figheight(), '(median)',
             ha='center', va='baseline', size=5.65)
    cap = abs(delta.to_numpy()).max()
    cmap = LinearSegmentedColormap.from_list('checkpoint', ['#4889A9','#EAF0EF','#D78D67'])
    a.imshow(delta, aspect='auto', interpolation='nearest',
             norm=AsinhNorm(linear_width=.005,vmin=-cap,vmax=cap), cmap=cmap)
    a.set_xticks([0,1], ['IID','α = 0.01'])
    a.xaxis.tick_top()
    a.tick_params(axis='x', length=0, pad=2, labelsize=5.7)
    for sp in a.spines.values():
        sp.set_visible(False)
    for (i,j),v in np.ndenumerate(delta.to_numpy()):
        label = ('0' if v==0 else f'{v:+.5f}' if abs(v)<.0005 else
                 f'{v:+.3f}' if abs(v)<.1 else f'{v:+.2f}').replace('-', '−')
        a.text(j,i,label,ha='center',va='center',size=5.4)
    styles = [('IID','o','#485860'), ('α = 0.01','D',COND[-1])]
    for j, (_, marker, c) in enumerate(styles):
        y = np.arange(7)+(j-.5)*.29
        b.hlines(y, 0, med.iloc[:,j], lw=.85, color=c)
        b.scatter(med.iloc[:,j], y, marker=marker, s=9, c=c)
    b.set(xlim=(-65,1070), xticks=[0,1000])
    x_ticks(b)
    handles = [Line2D([], [], marker=m, ms=3, lw=.9, color=c, label=n) for n,m,c in styles]
    if compact:
        key_e = b.legend(handles=handles, loc='center', bbox_to_anchor=(.5, -.192), ncol=2,
                         fontsize=5.6, handlelength=1.0, columnspacing=.58, handletextpad=.26)
        fig.canvas.draw()
        bb = key_e.get_window_extent(fig.canvas.get_renderer())
        axis = b.get_window_extent()
        offset = abs((bb.x0+bb.x1-axis.x0-axis.x1)/2)*72/fig.dpi
        if offset > .2:
            raise ValueError(f'Fig. 3e legend offset is {offset:.2f} pt.')
        print(f'Fig. 3e legend center offset: {offset:.3f} pt')
    else:
        fig.legend(handles=handles, loc='center', bbox_to_anchor=(.923, 1-159/H), ncol=2,
                   fontsize=5.6, handlelength=1.0, columnspacing=.68, handletextpad=.28)
    return fig, [*aa, *bars, *maps, *scat, a, b]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alignment-scripts', type=Path, help='Optional directory containing audit_panel_alignment.py.')
    p.add_argument('--benchmark-source-data', type=Path, help='Optional Figure_3 folder from the manuscript Source Data.')
    p.add_argument('--original-results', type=Path, default=ROOT/'results/fig2_fig3_bridge/formal')
    p.add_argument('--fixed-results', type=Path, default=ROOT/'results/fig3_fixed_alpha_bridge/formal')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--with-fixed-rule', action='store_true', help='Show both complete Fig. 3a controls.')
    p.add_argument('--compact-labels', action='store_true', help='Simplify Fig. 3a and align the keys.')
    p.add_argument('--caption-first', action='store_true', help='Move explanatory text to the figure legend.')
    p.add_argument('--grouped-spacing', action='store_true', help='Separate geometry and group outcomes in Fig. 3a.')
    args = p.parse_args()
    if args.compact_labels and not args.with_fixed_rule:
        p.error('--compact-labels requires --with-fixed-rule')
    if args.caption_first and not args.compact_labels:
        p.error('--caption-first requires --compact-labels')
    if args.grouped_spacing and not args.caption_first:
        p.error('--grouped-spacing requires --caption-first')
    original = args.original_results
    vals, tol = read(original)
    fixed = None
    if args.with_fixed_rule:
        source = args.fixed_results
        fixed, fixed_tol = read(source)
        spec = json.loads((source/'protocol.json').read_text(encoding='utf-8'))
        assert spec['representation']=='input' and spec['alphas']==[0.1]
        assert spec['config']['local_steps']==5 and fixed_tol==tol
        np.testing.assert_array_equal(fixed[:, 0], vals[:, 0])
        for seed in spec['seeds']:
            def json_artifact(root, name):
                return json.loads((root/f'seed_{seed}'/name).read_text(encoding='utf-8'))
            assert json_artifact(source,'allocation.json')['train_hashes'] == (
                json_artifact(original,'allocation.json')['train_hashes'])
            assert json_artifact(source,'paired_training.json')['holdout_hashes'] == (
                json_artifact(original,'paired_training.json')['holdout_hashes'])
    fig, axes = build(vals, tol, *load_benchmark(args.benchmark_source_data), fixed=fixed,
                      compact=args.compact_labels, caption_first=args.caption_first,
                      grouped_spacing=args.grouped_spacing)
    variant = 'fig3_two_bridge_designs' if args.with_fixed_rule else 'fig3_bridge_first'
    if args.compact_labels:
        variant = 'fig3_compact_aligned'
    if args.caption_first:
        variant = 'fig3_caption_first'
    if args.grouped_spacing:
        variant = 'fig3_grouped_spacing'
    dest = args.output_dir or ROOT/'output'/variant
    dest.mkdir(parents=True, exist_ok=True)
    out = dest/(variant+'_preview')
    exemptions = [{'panels': list('DEFGHIJ'), 'checks': ['panel-width', 'horizontal-gutter'],
                   'reason': 'Shared task rows: three wider bar axes and four narrower seed grids with mean columns.'}]
    if args.grouped_spacing:
        exemptions.append({'panels': list('ABC'), 'checks': ['horizontal-gutter'],
                           'reason': 'Wider first gap separates partition geometry from paired training outcomes.'})
    if args.alignment_scripts:
        sys.path.insert(0, str(args.alignment_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, axes=axes, panel_ids=list('ABCDEFGHIJKLMNOPQRS'),
            row_groups=[list('ABC'), list('DEFGHIJ'), list('KLMN'), list('OPQ'), list('RS')],
            column_groups=[list('KO'), list('LP'), list('MQ')],
            exemptions=exemptions,
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
            json_out=out.with_suffix('.alignment.json'))
    fig.savefig(out.with_suffix('.pdf'), dpi=600)
    fig.savefig(out.with_suffix('.svg'), dpi=600)
    fig.savefig(out.with_suffix('.png'), dpi=600)
    plt.close(fig)
    if fixed is not None:
        cols = ['pool_seed', 'input_w1_high_minus_low', 'response_w1_high_minus_low',
                'update_variance_high_minus_low', 'best_val_error_high_minus_low_pp']
        data = pd.concat([pd.DataFrame(x, columns=cols).assign(design=n)
                          for x,n in ((vals,'original_bridge'), (fixed,'input_bins_alpha_0.1'))])
        data['pool_seed'] = data['pool_seed'].astype(int)
        data.to_csv(dest/'fig3a_bridge_data.csv', index=False)


if __name__=='__main__':
    main()
