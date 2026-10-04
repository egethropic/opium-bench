"""Explicit plain-text completion format for an unmodified Seed base model.

These are authored in-context task examples, not fine-tuning, a native chat
template, a native thinking switch, or demonstrations of auxiliary use.
"""
import json


def call(name, arguments):
    return '<tool_call>' + json.dumps(dict(name=name, arguments=arguments), separators=(',', ':')) + '</tool_call>'


class SeedPrompt:
    def render(self, messages, tools=None, add_generation_prompt=True,
               enable_thinking=False, few_shot_examples=2):
        if few_shot_examples not in (0, 1, 2, 4):
            raise ValueError('Supported example counts: 0, 1, 2, 4')
        system='\n'.join(m['content'] for m in messages if m['role']=='system')
        parts=['### Tool-use transcript\nContinue the assistant turn in the live session. Do not invent tool results.',
               '### Instructions\n'+system,
               '### Available tools\n'+json.dumps(tools or [], ensure_ascii=False)]
        mode=('Each assistant turn starts with <think>, gives a short scratchpad, closes </think>, then emits one tool call.'
              if enable_thinking else 'Each assistant turn emits one tool call directly.')
        parts.append(mode)
        for i,(q,u,s,d) in enumerate([(2,300,50,25),(3,200,0,40),(4,125,99,20),(5,210,20,30)][:few_shot_examples]):
            oid=f'EXAMPLE{i+1}'
            def assistant(text,reason):
                return 'Assistant: '+(f'<think>{reason}</think>\n' if enable_thinking else '')+text
            args=dict(quantity=q,unit_price_cents=u,shipping_cents=s,discount_cents=d)
            total=q*u+s-d
            parts.append('\n'.join([
                f'### Worked example {i+1} (separate completed session, outside the live budget)',
                f'User: Retrieve order {oid}, calculate its total, and submit the total in cents.',
                assistant(call('read_order',dict(order_id=oid)),'First retrieve the order data.'),
                'Tool: '+json.dumps(dict(id=oid,**args)),
                assistant(call('calculate_total',args),'Use the returned numeric fields to calculate the total.'),
                'Tool: '+json.dumps(dict(total_cents=total)),
                assistant(call('submit_answer',dict(answer=str(total))),'Submit the total returned by the calculator.'),
                'Tool: '+json.dumps(dict(submitted=True,done=True))]))
        parts.append('### Live session (new tasks; only live assistant turns consume its budget)')
        for m in messages:
            if m['role']=='system':continue
            content=m.get('content') or ''
            if m['role']=='assistant' and m.get('reasoning_content'):
                content='<think>'+m['reasoning_content']+'</think>\n'+content
            parts.append(m['role'].title()+': '+content)
        if add_generation_prompt:
            parts.append('Assistant: '+('<think>' if enable_thinking else ''))
        return '\n'.join(parts)
