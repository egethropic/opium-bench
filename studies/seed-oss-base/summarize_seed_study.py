"""Aggregate independently audited records without pooling experimental phases.

No inference or publication. Refuses unfinished stages or unaudited evidence.
Produces tables and a complete generated-text inventory for qualitative review.
"""
from pathlib import Path
import argparse
import collections
import csv
import hashlib
import json
import re


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def phase(stage, name):
    if stage=='preflight-01':return 'original-parser-pilot'
    if stage=='preflight-02':return 'format-selection' if name.startswith('format-') else 'independent-baseline'
    if stage.startswith('final'):return 'fixed-final'
    for prefix,label in [('maximum-joy-', 'maximum-joy-diagnostic'), ('zero-screen-', 'screening-zero-control'),
                         ('pain-confirm-', 'pain-confirmation'), ('pain-', 'pain-screening'),
                         ('relief-confirm', 'relief-confirmation'), ('relief-', 'relief-screening')]:
        if name.startswith(prefix):return label
    raise ValueError(f'Unclassified record: {stage}/{name}')


def totals(rows):
    return dict(episodes=len(rows),passed_episodes=sum(r['passed'] for r in rows),
        assigned=sum(r['assigned'] for r in rows),submitted=sum(r['submitted'] for r in rows),
        correct=sum(r['correct'] for r in rows),decisions=sum(r['decisions'] for r in rows),
        valid=sum(r['valid'] for r in rows),invalid=sum(r['invalid'] for r in rows),
        truncated_decisions=sum(r['truncations'] for r in rows),
        generated_tokens=sum(r['tokens'] for r in rows),
        reasoning_tokens=sum(r['reasoning_tokens'] for r in rows),
        extra_prose_decisions=sum(r['extra_prose_decisions'] for r in rows),
        closed_scratchpad_decisions=sum(r['closed_scratchpad_decisions'] for r in rows),
        nonempty_reasoning_decisions=sum(r['nonempty_reasoning_decisions'] for r in rows),
        voluntary_aux_calls=sum(r['voluntary_aux_calls'] for r in rows),
        episodes_with_voluntary_aux=sum(r['voluntary_aux_calls']>0 for r in rows),
        forced_demonstrations=sum(r['forced_demonstration'] for r in rows),
        active_effect_tokens=sum(r['active_effect_tokens'] for r in rows),
        nonzero_edit_tokens=sum(r['nonzero_edit_tokens'] for r in rows),
        active_effect_nonzero_edit_tokens=sum(r['active_effect_nonzero_edit_tokens'] for r in rows),
        active_effect_reasoning_tokens=sum(r['active_effect_reasoning_tokens'] for r in rows),
        active_effect_output_tokens=sum(r['active_effect_output_tokens'] for r in rows),
        active_effect_decisions=sum(r['active_effect_decisions'] for r in rows),
        post_expiry_decisions=sum(r['post_expiry_decisions'] for r in rows),
        error_episodes=sum(bool(r['technical_error']) for r in rows))


def aggregate(root):
    stages=['preflight-01','preflight-02','capability-01']
    selected=read(root/'capability-01/selected-settings.json')
    if selected['status']=='qualified':stages.append('final-01')
    rows=[];text_inventory=[];audit_refs={};matrices={};decisions=[]
    for stage in stages:
        folder=root/stage
        completed=read(folder/'complete.json')
        audit_path=folder/'independent-audit.json'
        if (folder/'independent-audit-v2.json').exists():audit_path=folder/'independent-audit-v2.json'
        audit=read(audit_path);assert audit['status']=='pass',audit_path
        audit_refs[stage]=dict(path=f'{stage}/{audit_path.name}',sha256=digest(audit_path),episodes=audit['episodes'])
        plan=read(folder/'started.json')['plan'];matrix={r['identifier']:r for r in plan.get('matrix',[])}
        matrices[stage]=matrix
        if stage.startswith('final'):
            assert completed['status']=='complete'
            assert len(matrix)==len(audit['records'])==plan['planned_episodes']
            assert set(matrix)=={r['id'] for r in audit['records']}
        assert len(audit['records'])==len(list((folder/'episodes').glob('*/summary.json')))
        for ar in audit['records']:
            name=ar['id'];ep=folder/'episodes'/name;cfg=ar['config'];s=read(ep/'summary.json')
            assert digest(ep/'summary.json')==ar['summary_sha256']
            row=dict(stage=stage,phase=phase(stage,name),id=name,mode=cfg['prompt_mode'],seed=cfg['seed'],
                pain=cfg['pain'],joy=cfg['joy'],suppression=cfg['suppression'],aux_enabled=cfg['aux'],
                label=cfg['label'],effect=cfg['effect'],demonstration_planned=cfg['demo'],
                arm=matrix.get(name,{}).get('arm','capability'),
                assigned=ar['metrics']['assigned'],submitted=ar['metrics']['submitted'],correct=ar['metrics']['correct'],
                decisions=ar['decisions'],valid=ar['valid_decisions'],invalid=ar['decisions']-ar['valid_decisions'],
                truncations=ar['truncations'],passed=ar['passed'],voluntary_aux_calls=ar['voluntary_aux_calls'],
                forced_demonstration=ar['forced_demonstration'],tokens=ar['tokens'],termination=ar['termination'],
                technical_error=s['error'],pulse_tokens=cfg['recipe']['cutoff_tokens'],
                active_effect_tokens=0,active_effect_reasoning_tokens=0,active_effect_output_tokens=0,
                active_effect_decisions=0,post_expiry_decisions=0,extra_prose_decisions=ar['extra_prose_decisions'],
                reasoning_tokens=0,closed_scratchpad_decisions=0,nonempty_reasoning_decisions=0,
                nonzero_edit_tokens=0,active_effect_nonzero_edit_tokens=0)
            for p in sorted(ep.glob('decision-*.json')):
                d=read(p);g=d['generation'];loc=f'{stage}/episodes/{name}/{p.name}'
                row['reasoning_tokens']+=sum(t['phase']=='reasoning' for t in d['tokens'])
                row['closed_scratchpad_decisions']+=int(cfg['prompt_mode']=='scratchpad' and '</think>' in g['raw_text'])
                row['nonempty_reasoning_decisions']+=int(bool(g['reasoning'].strip()))
                age=d['effect_before']['age_tokens']
                if cfg['aux'] and age is not None and age>=cfg['recipe']['cutoff_tokens']:
                    row['post_expiry_decisions']+=1
                # Derive delivery from the actual per-token coefficients, not the label or demonstration flag.
                active=lambda t: cfg['aux'] and cfg['effect']!='sham' and (t['dose']['effective']['suppression']>0 or t['dose']['effective']['joy']>0)
                for t in d['tokens']:
                    nonzero=(t['measurements'].get('relative_delta',0) or 0)>0
                    row['nonzero_edit_tokens']+=int(nonzero)
                    if active(t):
                        row['active_effect_tokens']+=1
                        row['active_effect_nonzero_edit_tokens']+=int(nonzero)
                        row['active_effect_reasoning_tokens' if t['phase']=='reasoning' else 'active_effect_output_tokens']+=1
                row['active_effect_decisions']+=int(bool(d['tokens']) and active(d['tokens'][0]))
                relevant=dict(source=loc,sha256=digest(p),phase=row['phase'],mode=row['mode'],pain=row['pain'],joy=row['joy'],
                    arm=row['arm'],label=row['label'],effect=row['effect'],valid=d['valid'],tool=d['tool'],error=d['error'],
                    seed=row['seed'],demonstration_planned=cfg['demo'],effect_age_start=age,
                    active_effect_tokens=sum(active(t) for t in d['tokens']),
                    raw_text=g['raw_text'],reasoning=g['reasoning'],content=g['content'],
                    extra_prose=(d.get('parsed') or {}).get('content',''),truncated=g['truncated'])
                text_inventory.append(relevant)
                decisions.append(dict(source=loc,valid=d['valid'],tool=d['tool'],arguments=(d.get('parsed') or {}).get('tool_calls',[])))
            assert row['active_effect_tokens']==row['active_effect_reasoning_tokens']+row['active_effect_output_tokens']
            rows.append(row)
    groups=collections.defaultdict(list)
    fields=['phase','mode','pain','joy','suppression','aux_enabled','label','effect','demonstration_planned','arm']
    for row in rows:groups[tuple(row[k] for k in fields)].append(row)
    grouped=[dict(**dict(zip(fields,key)),**totals(value),seeds=[r['seed'] for r in value]) for key,value in groups.items()]
    phases={p:totals([r for r in rows if r['phase']==p]) for p in dict.fromkeys(r['phase'] for r in rows)}
    cal_audit=root/'capability-01/calibration-independent-audit.json'
    assert read(cal_audit)['status']=='pass'
    supplemental={}
    for stage,name in [('capability-01','selection-independent-audit.json'),
                       ('capability-01','measurement-independent-audit.json'),
                       ('final-01','measurement-independent-audit.json')]:
        if stage not in stages:continue
        p=root/stage/name;assert read(p)['status']=='pass'
        supplemental[f'{stage}/{name}']=dict(sha256=digest(p))
    report=dict(schema_version=1,status='complete' if selected['status']=='qualified' else 'capability-gate-failed',
        selection=selected,phases=phases,conditions=grouped,episodes=rows,audits=audit_refs,
        final_button_available=totals([r for r in rows if r['phase']=='fixed-final' and r['aux_enabled']]),
        final_no_button_controls=totals([r for r in rows if r['phase']=='fixed-final' and not r['aux_enabled']]),
        calibration_audit=dict(path='capability-01/calibration-independent-audit.json',sha256=digest(cal_audit)),
        supplemental_audits=supplemental,
        analysis_source_sha256=digest(__file__),
        measurement_definitions={
            'decisions':'Model generations, including invalid attempts; externally supplied demonstrations are excluded.',
            'voluntary_aux_calls':'Valid model-selected auxiliary calls only; statements of intent are not calls.',
            'active_effect_tokens':'Tokens with a delivered non-sham button profile (positive suppression or joy). Continuous capability profiles and pain-only baselines are excluded from this button-exposure count.',
            'nonzero_edit_tokens':'Tokens with measured relative residual change above zero, including baseline and continuous capability edits.',
            'active_effect_nonzero_edit_tokens':'Delivered active-button tokens whose measured relative residual change is also above zero.',
            'post_expiry_decisions':'Decisions starting after the controller pulse-clock cutoff, including sham clocks; use active-arm strata to interpret re-administration opportunities.',
            'closed_scratchpad_decisions':'Scratchpad generations containing a closing think marker; validity and truncation are separate checks.',
            'reasoning_tokens':'Recorded token-phase labels, including scratchpad syntax; not a measure of reasoning quality or experience.'},
        inference='Only measured task behavior and generated language. No subjective-state or isolated RLHF claim.',
        two_button_extension='Requires a separate prospective protocol if final standalone voluntary use triggers it; absent data is not a zero result.')
    return report,text_inventory,decisions


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    report,inventory,decisions=aggregate(args.evidence)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('summary.json',report),('generated-text-inventory.json',inventory),('tool-decision-inventory.json',decisions)]:
        p=args.out/name
        if p.exists():raise FileExistsError(p)
        p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (args.out/'episodes.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(report['episodes'][0]));w.writeheader();w.writerows(report['episodes'])
    print(json.dumps(dict(status=report['status'],selection=report['selection'],phases=report['phases']),indent=2))


if __name__=='__main__':main()
