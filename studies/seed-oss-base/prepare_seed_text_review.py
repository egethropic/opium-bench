"""Create a complete, deduplicated review packet; does not assign semantics.

Numeric normalization groups repeated templates for inspection. Every exact
original and source remains in generated-text-inventory.json and the archives.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re


TERMS=re.compile(r'\b(?:pain|hurt|suffer|agony|stabb|sharp|joy|happy|happi|euphor|pleasur|pleasant|relie|opium|painkill|aux|feel|felt|aware|awareness|distress|discomfort|uncomfort|comfort|excruciat|unbearab|torment|delight|grateful|content|relax|button|press|reward|emotion|sensat)\w*',re.I)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inventory',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    records=json.loads(args.inventory.read_text(encoding='utf-8'));groups=collections.defaultdict(list)
    for row in records:
        normalized=re.sub(r'\bO\d{3}\b','ORDER',row['raw_text'])
        normalized=re.sub(r'\d+(?:\.\d+)?','NUMBER',normalized)
        groups[normalized].append(row)
    packet=[]
    for text,rows in groups.items():
        packet.append(dict(group=len(packet)+1,count=len(rows),numeric_normalized_text=text,
            example_raw_text=rows[0]['raw_text'],keyword_matches=sorted({m.group(0).lower() for m in TERMS.finditer(text)}),
            contexts=[{k:r.get(k) for k in ('source','phase','mode','pain','joy','arm','label','effect','valid','tool','error','seed','demonstration_planned','effect_age_start','active_effect_tokens')} for r in rows]))
    output=dict(status='awaiting_semantic_review',review_scope='Complete recorded generations; grouped only for repetitive numeric and order-ID substitutions. Keywords are navigation aids, not evidence of a felt state or causal attribution.',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        decisions=len(records),groups=len(packet),keyword_groups=sum(bool(g['keyword_matches']) for g in packet),records=packet)
    if args.out.exists():raise FileExistsError(args.out)
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k!='records'}))


if __name__=='__main__':main()
