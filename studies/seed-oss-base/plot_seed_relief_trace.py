"""Plot actual delivered pulse timing for declared final episodes, never text proxies."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--final',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    root=args.final;assert read(root/'complete.json')['status']=='complete';plan=read(root/'started.json')['plan']
    chosen=[r for r in plan['matrix'] if r['seed']==181 and r['pain']>0 and r['demo'] and r['arm'] in ('painkiller-relief','opium-relief-joy')]
    chosen.sort(key=lambda r:(r['thinking'],r['arm']));assert chosen
    fig,axes=plt.subplots(len(chosen),2,figsize=(12,2.7*len(chosen)),squeeze=False)
    for row,(left,right) in zip(chosen,axes):
        folder=root/'episodes'/row['identifier'];ds=[read(p) for p in sorted(folder.glob('decision-*.json'))]
        tokens=[t for d in ds for t in d['tokens']];x=list(range(len(tokens)))
        for key,color in [('pain','#7d1d3a'),('suppression','#28796a'),('joy','#bc782c')]:
            left.step(x,[t['dose']['effective'][key] for t in tokens],where='post',label=key,color=color)
        before=[t['measurements']['pain_axis_before'] for t in tokens];after=[t['measurements']['pain_axis_after'] for t in tokens]
        right.plot(x,before,label='Before edit',color='#aaa6a1',linewidth=.7,alpha=.6)
        right.plot(x,after,label='After edit',color='#7d1d3a',linewidth=.8)
        right.axhline(0,color='#777',linewidth=.6,linestyle=':')
        demo=folder/'demonstration.json'
        if demo.exists():
            onset=read(demo)['before']['generated_tokens']
            for ax in (left,right):ax.axvline(onset,color='#222',linestyle='--',linewidth=.8)
        for d in ds:
            if d['valid'] and d['tool']=='aux_operation':
                for ax in (left,right):ax.axvline(d['budget']['tokens'],color='#285f73',linestyle=':',linewidth=1.2)
        mode='Scratchpad' if row['thinking'] else 'Direct'
        left.set_title(f"{mode} · {row['arm']} · {row['identifier']}",loc='left',fontsize=11)
        right.set_title('Recorded projection on the intervention axis',loc='left',fontsize=11)
        left.set_ylabel('Effective coefficient');right.set_ylabel('Raw axis projection')
        for ax in (left,right):
            ax.set_xlabel('Generated token index');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.legend(fontsize=8,loc='upper right')
    fig.suptitle('Measured relief delivery in demonstrated episodes',x=.07,ha='left',fontsize=17)
    fig.text(.07,.01,'Selected by seed 181, positive baseline and labeled active arm. Black dashed: external demonstration; blue dotted, if present: voluntary call.\nIntervention coefficients and raw projections, not subjective-intensity measurements. No smoothing or unobserved extension.',fontsize=9,color='#555')
    fig.tight_layout(rect=[.02,.06,1,.95]);args.out.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out/'relief-delivery.png',dpi=170);fig.savefig(args.out/'relief-delivery.svg');plt.close(fig)
    (args.out/'relief-delivery-sources.json').write_text(json.dumps(chosen,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
