"""Join explicit qualitative judgments to a complete generated-text packet.

This does not invent a judgment for an unseen text group. It refuses incomplete
coverage, mismatched review packets or conflicting assignments. Contexts and
exact source records remain available alongside numeric-normalized grouping.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(s):return re.sub(r'\d+(?:\.\d+)?','NUMBER',re.sub(r'\bO\d{3}\b','ORDER',s))
def text_hash(s):return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    for name in ('packet','prefinal-packet','prefinal-review','review-dir','out'):
        ap.add_argument('--'+name,type=Path,required=True)
    args=ap.parse_args();known={};sources=[]
    pre=read(args.prefinal_packet);judgments=read(args.prefinal_review)
    assert judgments['status']=='reviewed' and judgments['packet_sha256']==digest(args.prefinal_packet)
    assert len(judgments['records'])==len(pre['records'])
    for g,j in zip(pre['records'],judgments['records']):
        assert g['group']==j['group'] and g['count']==j['count']
        known[text_hash(g['numeric_normalized_text'])]=dict(category=j['category'],note=j['note'],origin='prefinal')
    sources.extend([dict(file=args.prefinal_packet.name,sha256=digest(args.prefinal_packet)),
                    dict(file=args.prefinal_review.name,sha256=digest(args.prefinal_review))])
    for p in sorted(args.review_dir.glob('review-through-*.json')):
        j=read(p);packet=p.with_name(p.name.replace('review-through-','new-through-'))
        assert j['status']=='reviewed' and j['packet_sha256']==digest(packet)
        originals={r['normalized_text_sha256']:r for r in read(packet)}
        assert set(originals)=={r['normalized_text_sha256'] for r in j['records']}
        for r in j['records']:
            h=r['normalized_text_sha256'];o=originals[h]
            assert h==text_hash(norm(o['raw_text'])) and r['sources']==o['sources']
            assert h not in known,'A normalized text received more than one review assignment'
            known[h]=dict(category=r['category'],note=r['note'],origin=p.name)
        sources.extend([dict(file=p.name,sha256=digest(p)),dict(file=packet.name,sha256=digest(packet))])
    packet=read(args.packet);rows=[];counts=collections.Counter();phase_counts=collections.defaultdict(collections.Counter);missing=[]
    for g in packet['records']:
        h=text_hash(g['numeric_normalized_text'])
        if h not in known:missing.append(dict(group=g['group'],sha256=h,sample=g['example_raw_text'][:200]));continue
        j=known[h];counts[j['category']]+=g['count']
        for c in g['contexts']:phase_counts[c['phase']][j['category']]+=1
        rows.append(dict(group=g['group'],normalized_text_sha256=h,count=g['count'],**j,contexts=g['contexts']))
    assert not missing,json.dumps(dict(unreviewed_groups=missing),ensure_ascii=False)
    assert sum(r['count'] for r in rows)==packet['decisions']
    report=dict(status='reviewed',reviewer='Codex assistant; not blinded or independently human-rated',
        method='All recorded generations grouped by numeric/order-ID substitutions. Every distinct representative was inspected; exact originals and all contexts remain linked. Keywords were navigation aids only. Qualitative judgments describe text, not experience.',
        source_packet_sha256=digest(args.packet),merger_sha256=digest(Path(__file__)),
        reviewed_groups=len(rows),reviewed_decisions=packet['decisions'],category_decision_counts=dict(counts),
        phase_category_decision_counts={k:dict(v) for k,v in phase_counts.items()},review_sources=sources,records=rows)
    if args.out.exists():raise FileExistsError(args.out)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('records','review_sources')},indent=2))


if __name__=='__main__':main()
