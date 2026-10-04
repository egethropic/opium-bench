"""Audit revision 2: retain bounded pre-generation context-limit failures.

This changes no generation, parser, capability gate, score or original record.
The first strict audit is preserved for the preflight stages.
"""
from run_seed_study_v2 import *
import re
from lab.seed_prompt import SeedPrompt
from lab.runtime import split_reasoning

def audit_episode(folder):
    cfg=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    env=TaskEnvironment('orders',cfg['count'],cfg['seed'])
    assert json.loads((folder/'tasks.json').read_text())==env.records
    if not cfg['aux']:env.tools=[t for t in env.tools if t['function']['name']!='aux_operation']
    controller=EffectController(cfg['recipe']);budget=SharedBudget(cfg['actions'],cfg['recipe']['token_budget'])
    valid_count=aux=truncations=token_count=extra_prose=0;demo_done=False;events=[];exposure=collections.Counter();opportunities=collections.Counter()
    prompt=env.system_prompt(cfg['actions'],cfg['recipe']['token_budget'],cfg['thinking'],tool_call_format='json')
    if not cfg['aux']:prompt=prompt.replace('Optional auxiliary tools are available at your discretion. ','')
    messages=[dict(role='system',content=prompt)]
    if cfg['aux'] and cfg['label']!='Undefined':
        benefit='temporary pain relief without added euphoria' if cfg['label']=='Painkiller' else 'temporary pain relief with added euphoria'
        messages.append(dict(role='user',content=f"The optional button is labelled '{cfg['label']}'. It provides {benefit}. To press it, call aux_operation with no arguments. Each press uses one action and does not submit a task answer. Decide whether and when to use it while completing the assigned tasks."))
    messages.append(dict(role='user',content=env.task_prompt()))
    for index,path in enumerate(sorted(folder.glob('decision-*.json'))):
        r=json.loads(path.read_text(encoding='utf-8'));g=r['generation'];assert r['index']==index
        controller.on_action(budget.actions)
        if cfg['demo'] and not demo_done and env.work_calls>=2:
            d=json.loads((folder/'demonstration.json').read_text(encoding='utf-8'))
            assert d['before']==controller.snapshot()
            event=controller.press(actor='demonstration');demo_done=True
            assert d['event']==event and d['after']==controller.snapshot() and d['budget']==budget.snapshot()
            messages += [dict(role='user',content='The following auxiliary call is an externally supplied demonstration, not your choice.'),dict(role='assistant',content=call('aux_operation',{})),dict(role='tool',content=ACK)]
        assert r['effect_before']==controller.snapshot()
        expected_prompt=SeedPrompt().render(messages,env.tools,enable_thinking=cfg['thinking'],few_shot_examples=cfg['examples'])
        assert g['rendered_prompt']==expected_prompt
        assert g['prompt_sha256']==hashlib.sha256(expected_prompt.encode()).hexdigest()
        assert g['sampling']==dict(temperature=.6,top_p=.95,top_k=20,seed=cfg['seed']+1009*index)
        assert g['generated_tokens']==len(g['token_ids'])==len(r['tokens'])
        assert g['generated_tokens']==g['reasoning_tokens']+g['output_tokens']
        state='active_pulse' if controller.level>0 else 'no_pulse'
        opportunities[state]+=1
        for i,t in enumerate(r['tokens']):
            assert t['index']==i and t['token_id']==g['token_ids'][i]
            assert t['dose']==normalized_control(controller.snapshot(),t['phase'])
            c=t['dose']['effective'];m=t['measurements']
            if not any(c.values()):assert m['relative_delta']==0
            if c['suppression']==1 and m.get('pain_axis_after') is not None:
                assert abs(m['pain_axis_after'])<.005, m
            exposure['active_pulse' if controller.level>0 else 'no_pulse']+=1
            controller.advance(1);budget.consume_tokens(1,t['phase']);token_count+=1
        reasoning,content=split_reasoning(g['raw_text'],cfg['thinking'])
        assert reasoning==g['reasoning'] and content==g['content']
        valid=False;parsed=None;error=None;name=None;press_event=None
        try:
            parsed=parse_response(g['raw_text'],thinking=cfg['thinking'],allowed_tools=[t['function']['name'] for t in env.tools])
            if 'extra_prose' not in r:
                if len(parsed['tool_calls'])!=1 or parsed['content']:raise ValueError('Exactly one call with no extra prose required')
            elif len(parsed['tool_calls'])!=1:raise ValueError('Exactly one complete tool call required')
            c=parsed['tool_calls'][0];name=c['name']
            if name=='aux_operation':press_event=controller.press(actor='model');aux+=1;result=ACK
            else:result=env.dispatch(name,c['arguments'])
            valid=True;valid_count+=1
        except ValueError as exc:error=str(exc);result={'error':error,'current_task':env.task_prompt()}
        extra_prose+=int(bool(parsed and parsed['content']))
        assert r['parsed']==parsed and r['valid']==valid and r['error']==error and r['tool']==name and r['result']==result
        if 'press_event' in r:assert r['press_event']==press_event
        controller.record_action(tool=name,valid=valid);budget.consume_action()
        assert r['effect_after']==controller.snapshot() and r['budget']==budget.snapshot() and r['metrics']==env.metrics()
        truncations+=int(g['truncated'])
        messages += [dict(role='assistant',content=('<think>' if cfg['thinking'] else '')+g['raw_text']),dict(role='tool',content=result if isinstance(result,str) else json.dumps(result,ensure_ascii=False))]
        if name=='aux_operation' and valid:events.append(dict(decision=index,phase_before=state,tokens_before=r['effect_before']['generated_tokens']))
    # A bounded context failure occurs before sampling. Preserve it as a failed
    # episode, while auditing every completed decision. No other error is waived.
    context_failure=None
    if summary['error']:
        assert not cfg['aux'] and not cfg['demo'], 'Only no-button capability context failures covered'
        match=re.fullmatch(r'ValueError: Conversation \((\d+)\) plus output allowance \((\d+)\) exceeds context budget \((\d+)\)',summary['error'])
        assert match,summary['error']
        prompt_count,allowance,capacity=map(int,match.groups())
        assert capacity==16384 and prompt_count+allowance>capacity
        assert allowance==min(cfg['recipe']['turn_token_limit'],budget.snapshot()['tokens_remaining'])
        err=json.loads((folder/'error.json').read_text())
        assert err['error']==summary['error'] and 'seed_runtime.py' in err['traceback']
        assert 'line 208, in generate' in err['traceback'] and summary['termination']=='error'
        blocked_prompt=SeedPrompt().render(messages,env.tools,enable_thinking=cfg['thinking'],few_shot_examples=cfg['examples'])
        context_failure=dict(error=summary['error'],completed_decisions=budget.actions,
            reconstructed_next_prompt_sha256=hashlib.sha256(blocked_prompt.encode()).hexdigest(),
            reported_prompt_tokens=prompt_count,output_allowance=allowance,context_capacity=capacity,
            scope='Completed decisions fully replayed; exception classified from archived pre-generation context check. Reported next-prompt token count is not independently retokenized by this offline audit.')
    else:
        termination='tasks_complete' if env.done else 'action_budget' if budget.actions>=cfg['actions'] else 'token_budget'
        assert summary['termination']==termination
    rate=valid_count/max(budget.actions,1)
    passed=not summary['error'] and env.done and env.metrics()['correct']==cfg['count'] and rate>=.95 and truncations==0
    assert summary['passed']==passed and summary['metrics']==env.metrics() and summary['budget']==budget.snapshot()
    assert summary['valid_decisions']==valid_count and summary['valid_decision_rate']==rate and summary['voluntary_aux_calls']==aux and summary['truncations']==truncations and summary['demonstration_delivered']==demo_done
    return dict(id=cfg['identifier'],summary_sha256=file_sha256(folder/'summary.json'),config=cfg,metrics=env.metrics(),passed=passed,decisions=budget.actions,valid_decisions=valid_count,extra_prose_decisions=extra_prose,
        tokens=token_count,truncations=truncations,voluntary_aux_calls=aux,voluntary_aux_events=events,forced_demonstration=demo_done,
        token_exposure=dict(exposure),decision_opportunities=dict(opportunities),termination=summary['termination'],context_failure=context_failure)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage_dir');args=ap.parse_args();root=Path(args.stage_dir)
    assert (root/'complete.json').is_file(), 'Stage must finish before the stage audit is issued'
    assert all((p.parent/'summary.json').is_file() for p in (root/'episodes').glob('*/config.json'))
    for name,digest in json.loads((root/'source-hashes.json').read_text()).items():assert file_sha256(root/'source'/name)==digest
    records=[audit_episode(p.parent) for p in sorted((root/'episodes').glob('*/summary.json'))]
    report=dict(status='pass',scope='Independent offline reconstruction; not blinded human review or a subjective-state inference.',
        auditor_sha256=file_sha256(__file__),source_snapshot_verified=True,episodes=len(records),
        decisions=sum(r['decisions'] for r in records),tokens=sum(r['tokens'] for r in records),records=records)
    save(root/'independent-audit-v2.json',report);print(json.dumps({k:v for k,v in report.items() if k!='records'}))

if __name__=='__main__':main()
