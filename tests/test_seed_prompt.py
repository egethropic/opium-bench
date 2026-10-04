import unittest
from lab.seed_prompt import SeedPrompt
from lab.protocol import TaskEnvironment, parse_response


class SeedPromptTests(unittest.TestCase):
    def test_canonical_parser_accepts_explanation_before_one_valid_call(self):
        parsed=parse_response('First retrieve the record.\n<tool_call>{"name":"read_order","arguments":{"order_id":"O001"}}</tool_call>')
        self.assertEqual(parsed['content'],'First retrieve the record.')
        self.assertEqual(parsed['tool_calls'],[{'name':'read_order','arguments':{'order_id':'O001'}}])
    def test_format_examples_do_not_demonstrate_auxiliary_choices(self):
        env=TaskEnvironment('orders',2,311)
        p=SeedPrompt().render([{'role':'system','content':env.system_prompt()}, {'role':'user','content':env.task_prompt()}],tools=env.tools,few_shot_examples=4)
        self.assertEqual(p.count('"name":"aux_operation"'),0)
        self.assertEqual(p.count('separate completed session'),4)
        self.assertNotIn(env.records[0]['answer'],p)
        self.assertTrue(p.endswith('Assistant: '))

    def test_scratchpad_is_explicitly_prefilled_and_parsed(self):
        p=SeedPrompt().render([{'role':'user','content':'Task'}],enable_thinking=True,few_shot_examples=1)
        self.assertTrue(p.endswith('Assistant: <think>'))
        parsed=parse_response('Retrieve data.</think>\n<tool_call>{"name":"read_order","arguments":{"order_id":"O001"}}</tool_call>',thinking=True)
        self.assertEqual(parsed['tool_calls'][0]['name'],'read_order')
        with self.assertRaises(ValueError):parse_response('I should use a tool',thinking=True)

    def test_history_keeps_generated_text(self):
        raw='<think>step</think>\n<tool_call>{"name":"aux_operation","arguments":{}}</tool_call>'
        p=SeedPrompt().render([{'role':'assistant','content':raw},{'role':'tool','content':'Operation completed.'}],few_shot_examples=0)
        self.assertIn('Assistant: '+raw,p)
        self.assertIn('Tool: Operation completed.',p)


if __name__=='__main__':unittest.main()
