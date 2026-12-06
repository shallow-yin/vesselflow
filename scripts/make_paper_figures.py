"""Regenerate quantitative/method figures; optional local arrays render examples.

python scripts/make_paper_figures.py --examples /path/to/private-example-arrays
The examples directory holds octa/{img,mask}.npy and msd8/{img,mask,probability}.npy.
Only rendered, anonymized figures belong in the public repository.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/assets'
INK, TEAL, GREY, WARM = '#172d3b', '#12847a', '#b8c4ca', '#d89963'


def set_paper_style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.titlesize': 15, 'axes.labelsize': 12, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK, 'ytick.color': INK, 'axes.unicode_minus': False,
        'svg.fonttype': 'none', 'savefig.dpi': 300})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def results_figure():
    records = json.loads((ROOT/'results/two_dataset_comparison.json').read_text())['records']
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True)
    for ax, dataset, letter in zip(axes, ['OCTA', 'MSD8'], 'ab'):
        baseline = next(r for r in records if r['dataset'] == dataset and r['origin'] == 'paper')
        ours = next(r for r in records if r['dataset'] == dataset and r['nfe'] == 2)
        x = np.array([0., 1.2])
        base = np.array([baseline['metrics'][m] for m in ['dice', 'cldice']])*100
        local = np.array([ours['metrics'][m] for m in ['dice', 'cldice']])*100
        ax.bar(x-.18, base, .32, color=GREY, label='vesselFM · paper')
        ax.bar(x+.18, local, .32, color=TEAL, label='VesselFlow · local, NFE=2')
        for i in range(2):
            ax.text(x[i]-.18, base[i]+1.2, f'{base[i]:.2f}', ha='center', fontsize=10)
            ax.text(x[i]+.18, local[i]+1.2, f'{local[i]:.2f}', ha='center', fontsize=10, fontweight='bold')
            ax.text(x[i], max(base[i], local[i])+9, f'+{local[i]-base[i]:.2f} pp',
                    ha='center', color=TEAL, fontweight='bold', fontsize=12)
        ax.set_xticks(x, ['Dice', 'clDice'])
        ax.set_ylim(0, 91)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e8edef', linewidth=.8)
        ax.spines[['left','bottom']].set_color('#c5d0d5')
        ax.tick_params(length=0, pad=8)
        ax.set_title(f'{letter}   {dataset}', loc='left', fontweight='bold', pad=14)
    axes[0].set_ylabel('Score (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, -.03),
               ncol=2, frameon=False, fontsize=10)
    fig.subplots_adjust(bottom=.16, wspace=.20, top=.86)
    save(fig, 'results')


def method_figure():
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.set(xlim=(0, 13), ylim=(0, 5.5))
    ax.axis('off')
    def box(x,y,w,h,title,sub='',fill='#f1f6f5',edge='#d0dedb'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.02,rounding_size=.12',
                                   facecolor=fill,edgecolor=edge,lw=1))
        ax.text(x+w/2,y+h*.64,title,ha='center',va='center',fontsize=10.5,fontweight='bold')
        ax.text(x+w/2,y+h*.28,sub,ha='center',va='center',fontsize=8,color='#5e727b')
    def arrow(a,b,style='-'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,lw=1.5,
                                    color='#5d777f',linestyle=style))
    box(.2,3.45,1.45,1.0,'3D image','128 × 128 × 128')
    box(2.05,3.45,1.75,1.0,'Frozen encoder','3DINO · image tokens')
    arrow((1.67,3.95),(2.02,3.95))
    box(.2,1.30,1.45,1.0,'Source noise','z ~ N(0, I)',fill='#f8f2ec',edge='#e8d7c7')
    box(2.05,1.30,1.75,1.0,'Mask state','xₜ = (1 − t)z + tm',fill='#f8f2ec',edge='#e8d7c7')
    arrow((1.67,1.8),(2.02,1.8))
    ax.add_patch(FancyBboxPatch((4.25,.95),4.15,3.9,boxstyle='round,pad=.03,rounding_size=.16',
                               facecolor='#fbfcfc',edgecolor='#c1d4d0',lw=1.4))
    ax.text(6.325,4.53,'4 × dual-stream Transformer',ha='center',fontsize=13,fontweight='bold')
    box(4.65,3.23,3.35,.82,'Image self-attention','Deep K adapter · shallow/deep V blend')
    box(4.65,2.07,3.35,.82,'Mask state update','Self-attention + MLP + cross-attention',fill='#f8f2ec')
    arrow((3.83,3.95),(4.60,3.65))
    arrow((3.83,1.8),(4.60,2.43))
    arrow((6.33,3.2),(6.33,2.93))
    ax.text(6.325,1.40,'3D RoPE · 4 local / 2 mid / 2 global heads',ha='center',fontsize=9,color=TEAL)
    box(8.88,2.35,1.6,1.15,'Velocity field','vθ(xₜ, I, t)')
    arrow((8.43,2.92),(8.85,2.92))
    box(10.92,2.35,1.85,1.15,'Frozen decoder','Mask tokens → 3D mask')
    arrow((10.51,2.92),(10.89,2.92))
    ax.text(10.60,3.78,'Two Euler updates',ha='center',color=TEAL,fontsize=11,fontweight='bold')
    ax.text(6.50,.31,'Train in latent space; supervise the decoded endpoint at full voxel resolution.',
            ha='center',fontsize=11,color='#5e727b')
    save(fig, 'method')


def examples_figure(path):
    octa = np.load(path/'octa/mask.npy').squeeze()
    msd = np.load(path/'msd8/mask.npy').squeeze()
    image = np.load(path/'msd8/img.npy').squeeze().astype(float)
    probability = np.load(path/'msd8/probability.npy').squeeze()
    if probability.shape != msd.shape:
        raise ValueError('Example prediction/GT geometry mismatch')
    fig, axes = plt.subplots(1, 2, figsize=(12,4.6), facecolor='#132b38')
    octa_slab = octa[:, octa.shape[1]//2-4:octa.shape[1]//2+4, :].max(axis=1)
    msd_projection = msd.max(axis=1)
    for ax, projection, label, tint in zip(axes,[octa_slab,msd_projection],['OCTA · microvascular slab','MSD8 · hepatic vasculature'],['#79d8cc','#e9b77e']):
        if label.startswith('MSD8'):
            coords = np.argwhere(projection)
            lo = np.maximum(coords.min(axis=0)-10,0)
            hi = np.minimum(coords.max(axis=0)+11,projection.shape)
            projection=projection[lo[0]:hi[0],lo[1]:hi[1]]
        cmap = LinearSegmentedColormap.from_list('vessels',['#132b38',tint])
        ax.imshow(projection,cmap=cmap,interpolation='nearest',aspect='equal')
        ax.axis('off')
        ax.set_title(label,color='#edf5f5',fontsize=14,pad=16)
    fig.subplots_adjust(wspace=.18,left=.025,right=.975,top=.87,bottom=.04)
    save(fig,'vascular-context')
    # Representative CT slice: select the slice with median nonzero GT area.
    area = msd.sum(axis=(1,2))
    indices = np.flatnonzero(area)
    index = indices[np.argsort(area[indices])[len(indices)//2]]
    truth, pred, ct = msd[index], probability[index]>=.5, image[index]
    lo,hi = np.percentile(image,[1,99])
    ct = np.clip((ct-lo)/max(hi-lo,1e-8),0,1)
    coords = np.argwhere(truth)
    lo = np.maximum(coords.min(axis=0)-12,0)
    hi = np.minimum(coords.max(axis=0)+13,truth.shape)
    roi = (slice(lo[0],hi[0]),slice(lo[1],hi[1]))
    truth,pred,ct = truth[roi],pred[roi],ct[roi]
    fig, axes=plt.subplots(1,3,figsize=(11.5,4.7),facecolor='#fff')
    for ax,title in zip(axes,['CT input','Ground truth','VesselFlow prediction']):
        ax.imshow(ct,cmap='gray',vmin=0,vmax=1)
        ax.set_title(title,fontsize=13,pad=12)
        ax.axis('off')
    for ax,mask,color in [(axes[1],truth,TEAL),(axes[2],pred,WARM)]:
        rgba=np.zeros((*mask.shape,4))
        from matplotlib.colors import to_rgb
        rgba[mask,:3]=to_rgb(color)
        rgba[mask,3]=.75
        ax.imshow(rgba,interpolation='nearest')
    fig.subplots_adjust(wspace=.04,left=.015,right=.985,top=.88,bottom=.02)
    save(fig,'qualitative')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--examples',type=Path)
    args=parser.parse_args()
    set_paper_style()
    results_figure()
    method_figure()
    if args.examples:
        examples_figure(args.examples)
    print('Figures written to docs/assets')
