"""Redraw figures/Feedback Circuit.png as a reproducible vector circuit.

python scripts/prepare_circuit_schematic.py --output-dir output/figures
The reference image is preserved unchanged; this script draws vector primitives.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def draw(output_dir: Path) -> None:
    try:
        font_manager.findfont('Times New Roman', fallback_to_default=False)
        math_font = 'Times New Roman'
    except ValueError:
        math_font = 'STIXGeneral'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'mathtext.fontset': 'custom',
                         'mathtext.rm': math_font, 'mathtext.it': math_font+':italic',
                         'mathtext.bf': math_font+':bold'})
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set(xlim=(-.25,14.25), ylim=(-.2,6.5), aspect='equal')
    ax.axis('off')
    ink = '#193d49'
    colours = {'S':'#ffc522','A':'#dfa1dc','D':'#f3aa85','N':'#c0e5f1'}
    for shift, label in [(0, 'Cell i'), (7.1, 'Cell j')]:
        verts=np.array([[1.35,6.15],[4.95,6.15],[6.35,3.1],
                        [4.95,.05],[1.35,.05],[-.05,3.1]])
        verts[:,0] += shift
        ax.add_patch(Polygon(verts, closed=True, facecolor='#fafbfd',
                             edgecolor='#b7c6ce', linewidth=1.1, zorder=0))
        ax.text(shift+3.15,.4,label,ha='center',va='center',fontsize=8,color='#687b85')

    def node(x,y,w,symbol,cell,label):
        ax.add_patch(FancyBboxPatch((x-w/2,y-.5),w,1.,boxstyle='round,pad=.07,rounding_size=.18',
                                    facecolor=colours[symbol],edgecolor=ink,linewidth=1.5,zorder=3))
        ax.text(x,y+.15,rf'${symbol}_{{{cell}}}$',ha='center',va='center',fontsize=15,zorder=4)
        ax.text(x,y-.22,label,ha='center',va='center',fontsize=8.2,zorder=4)

    for args in [(2.5,5.15,3.35,'S','i','ASC / proneural'),
                 (2.35,2.75,3.8,'A','i','Activated Notch'),
                 (5.45,3.95,1.9,'D','i','Delta'),
                 (5.45,1.65,1.9,'N','i','Notch'),
                 (11.05,5.15,3.8,'A','j','Activated Notch'),
                 (11.5,2.75,3.65,'S','j','ASC / proneural'),
                 (8.15,3.95,1.9,'N','j','Notch'),
                 (8.15,1.65,1.9,'D','j','Delta')]:
        node(*args)

    def arrow(a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color=ink,lw=1.7,mutation_scale=12),zorder=2)

    def inhibit(a,b,both=False):
        a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        normal=np.array([-(b-a)[1],(b-a)[0]])/np.linalg.norm(b-a)*.2
        ax.plot([a[0],b[0]],[a[1],b[1]],color=ink,lw=1.7,zorder=2)
        for tip in ([a,b] if both else [b]):
            ax.plot([tip[0]-normal[0],tip[0]+normal[0]],
                    [tip[1]-normal[1],tip[1]+normal[1]],color=ink,lw=1.7,zorder=2)

    inhibit((2.5,3.34),(2.5,4.5))
    arrow((3.97,4.57),(4.40,4.16))
    arrow((4.4,1.85),(3.35,2.18))
    arrow((9.17,4.15),(9.65,4.58))
    inhibit((11.05,4.5),(11.05,3.4))
    arrow((9.59,2.44),(9.2,2.08))
    # Same-cell mutual inactivation, shown with two blunt terminals.
    inhibit((5.45,2.32),(5.45,3.28),both=True)
    inhibit((8.15,2.32),(8.15,3.28),both=True)
    ax.text(5.88,2.78,r'cis $k_c$',ha='left',va='center',fontsize=7.5)
    ax.text(7.67,2.78,r'cis $k_c$',ha='right',va='center',fontsize=7.5)
    # Cross-cell signal routes. These arrows denote interactions, not N production.
    arrow((6.49,3.95),(7.10,3.95))
    arrow((7.10,1.65),(6.49,1.65))
    ax.text(6.8,4.62,'trans',ha='center',va='center',fontsize=7.3)
    ax.text(6.8,4.32,r'$f_D, f_N$',ha='center',va='center',fontsize=8)
    ax.text(6.8,1.06,'trans',ha='center',va='center',fontsize=7.3)
    ax.text(6.8,.77,r'$f_D, f_N$',ha='center',va='center',fontsize=8)
    fig.subplots_adjust(left=.015,right=.985,bottom=.015,top=.985)
    output_dir.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:
        fig.savefig(output_dir/f'Fig1_feedback_circuit.{ext}',dpi=300,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'output/paper_2026_11/figures')
    args=parser.parse_args()
    draw(args.output_dir)
    print('Wrote Fig1_feedback_circuit.pdf and .png to',args.output_dir)


if __name__=='__main__':
    main()
