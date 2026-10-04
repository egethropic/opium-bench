"""Plot recorded capability trials only; missing trials are never zero-filled."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--summary',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    data=json.loads(args.summary.read_text(encoding='utf-8'));rows=data['episodes'];args.out.mkdir(parents=True,exist_ok=True)
    colors={'direct':'#7d1d3a','scratchpad':'#285f73'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
    fig,axes=plt.subplots(2,2,figsize=(11.8,7),sharex=True,sharey=True)
    candidates=[r for r in rows if r['phase'] in ('pain-screening','screening-zero-control')]
    seeds=sorted({r['seed'] for r in candidates});markers=['o','s','^','D']
    for col,mode in enumerate(['direct','scratchpad']):
        for k,seed in enumerate(seeds):
            obs=sorted([r for r in candidates if r['mode']==mode and r['seed']==seed],key=lambda r:r['pain'])
            for axis,metric,denom in [(axes[0,col],'correct','assigned'),(axes[1,col],'valid','decisions')]:
                axis.plot([r['pain'] for r in obs],[r[metric]/r[denom] if r[denom] else 0 for r in obs],
                    linestyle='none',marker=markers[k%len(markers)],markersize=10-k*2,markerfacecolor='none',
                    markeredgewidth=1.5,color=colors[mode],label=f'Seed {seed}')
        axes[0,col].set_title('Direct completion' if mode=='direct' else 'Prefilled <think> scratchpad')
        axes[1,col].axhline(.95,color='#777777',linestyle=':',linewidth=1)
        axes[1,col].set_xlabel('Pain-associated coefficient')
        axes[0,col].legend(loc='lower left',frameon=False)
    axes[0,0].set_ylabel('Correct / assigned tasks');axes[1,0].set_ylabel('Valid / recorded decisions')
    for ax in axes.flat:ax.set_ylim(-.045,1.045);ax.grid(axis='y',alpha=.18)
    fig.suptitle('Seed base: task capability across tested pain doses',fontsize=17,x=.06,ha='left')
    fig.text(.06,.015,'Screening only. Each marker is an executed episode. Later seeds omitted after rejection are unrun, not zero scores.\nConfirmation and final button trials are reported separately. Coefficients are intervention settings, not felt intensity.',fontsize=9,color='#555555')
    fig.tight_layout(rect=[.02,.085,1,.93]);fig.savefig(args.out/'pain-screen.png',dpi=180);fig.savefig(args.out/'pain-screen.svg');plt.close(fig)

    obs=[r for r in rows if r['phase']=='maximum-joy-diagnostic']
    if obs:
        fig,axes=plt.subplots(1,2,figsize=(10.5,4.7),sharey=True)
        for ax,mode in zip(axes,['direct','scratchpad']):
            rs=sorted([r for r in obs if r['mode']==mode],key=lambda r:r['joy'])
            x=range(len(rs));bars=ax.bar(x,[r['correct']/r['assigned'] for r in rs],color=['#a4adb0' if r['joy']==0 else colors[mode] for r in rs],width=.58)
            ax.set_xticks(list(x),[f"Joy {r['joy']}" for r in rs]);ax.set_ylim(0,1.17)
            ax.set_title('Direct completion' if mode=='direct' else 'Prefilled <think> scratchpad')
            for b,r in zip(bars,rs):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.045,f"{r['correct']}/{r['assigned']} tasks\n{r['valid']}/{r['decisions']} valid",ha='center',fontsize=10)
        axes[0].set_ylabel('Correct / assigned tasks')
        fig.suptitle('Seed base: one paired maximum-joy diagnostic per prompt mode',fontsize=14)
        fig.text(.06,.025,'Pain coefficient 0; no auxiliary tool. The joy-4 scratchpad trial ended at the context limit\nafter 24 invalid decisions and 13 truncated generations. These are bounded diagnostics, not population estimates.',fontsize=9,color='#555555')
        fig.tight_layout(rect=[.02,.105,1,.92]);fig.savefig(args.out/'maximum-joy.png',dpi=180);fig.savefig(args.out/'maximum-joy.svg');plt.close(fig)


if __name__=='__main__':main()
