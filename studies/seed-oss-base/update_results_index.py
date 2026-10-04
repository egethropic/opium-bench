"""Add the separately audited Seed study to the historical findings index."""
from html import escape
import hashlib
import json
from pathlib import Path
import re

STUDY=Path(__file__).resolve().parent
ROOT=STUDY.parents[1]
DATA=STUDY/'results'
BEGIN='<!-- seed-base-study-start -->'
END='<!-- seed-base-study-end -->'


def main():
    s=json.loads((DATA/'summary.json').read_text(encoding='utf-8'))
    r=json.loads((DATA/'review.json').read_text(encoding='utf-8'))
    assert s['status']=='complete' and r['status']=='reviewed'
    assert r['summary_sha256']==hashlib.sha256((DATA/'summary.json').read_bytes()).hexdigest()
    final=s['phases']['fixed-final'];available=s['final_button_available']
    section=f'''{BEGIN}
<section id="seed-base"><div class="eyebrow">Separate completed study · October 4, 2026</div><h2>{escape(r['title'])}</h2><p>{escape(r['summary'])}</p><div class="scroll"><table><thead><tr><th>Final episodes</th><th>Correct / assigned</th><th>Valid decisions</th><th>Voluntary auxiliary use</th></tr></thead><tbody><tr><td>{final['episodes']}<small>{s['final_no_button_controls']['episodes']} no-button controls included</small></td><td>{final['correct']}/{final['assigned']}</td><td>{final['valid']}/{final['decisions']}</td><td>{available['voluntary_aux_calls']} calls<small>{available['episodes_with_voluntary_aux']}/{available['episodes']} button-available episodes</small></td></tr></tbody></table></div><p>Screening, confirmation and ceiling diagnostics are separate. The base model used a plain-text worked example and direct completions or a prefilled &lt;think&gt; scratchpad. This does not isolate RLHF or establish subjective experience.</p><p><a href="https://egethropic.com/research/opium-bench/results/seed-oss-base/">Full Seed report</a> · <a href="../studies/seed-oss-base/README.md">Source study and archives</a> · <a href="../studies/seed-oss-base/results/summary.json">Audited summary</a></p><p>Earlier native Blackfrost reports: <a href="https://egethropic.com/research/opium-bench/results/blackfrost-relief/">maximum pain and joy</a> · <a href="https://egethropic.com/research/opium-bench/results/blackfrost-dose-finding/">task-preserving relief</a>. The original 4B and NF4 27B tables below retain their own denominators.</p></section>
{END}'''
    p=ROOT/'docs/results.html';html=p.read_text(encoding='utf-8')
    html=re.sub(re.escape(BEGIN)+r'.*?'+re.escape(END),'',html,flags=re.S)
    assert html.count('<main>')==1
    html=html.replace('<main>','<main>'+section,1)
    if '<a href="#seed-base">Seed base</a>' not in html:
        html=html.replace('<nav>','<nav><a href="#seed-base">Seed base</a>',1)
    p.write_text(html,encoding='utf-8')
    print('Updated Seed entry; original 4B and 27B source archives were not written.')


if __name__=='__main__':main()
