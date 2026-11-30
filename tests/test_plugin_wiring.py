"""register(ctx) end to end: llm_request middleware projects, obs_recall reads it back."""
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sol_pi_hermes.config import SolPiConfig
from sol_pi_hermes.plugin import register


ROUTE = dict(provider='custom', base_url='http://127.0.0.1:8000/v1', model='fixture', api_mode='chat_completions')


class Ctx:
    def __init__(self):
        self.tools, self.middleware = {}, {}

    def register_tool(self, **kw):
        self.tools[kw['name']] = kw['handler']

    def register_middleware(self, kind, fn):
        self.middleware[kind] = fn


class PluginWiringTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        patcher = patch('sol_pi_hermes.config._hermes_home', return_value=self.home)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.content = 'synthetic observation\n' * 1200
        self.request = {'model': 'm', 'messages': [
            {'role': 'tool', 'tool_call_id': 'c1', 'content': self.content},
            {'role': 'assistant', 'content': '1'}, {'role': 'assistant', 'content': '2'}]}

    def test_enabled_middleware_projects_and_recall_is_session_scoped(self):
        ctx = Ctx()
        register(ctx, SolPiConfig(observation_pack=True))
        for i in range(3):
            out = ctx.middleware['llm_request'](request=self.request, session_id='s1', api_request_id=str(i), **ROUTE)
        self.assertEqual(out['source'], 'sol-pi')
        projected = out['request']['messages'][0]
        self.assertNotEqual(projected['content'], self.content)
        self.assertEqual(out['request']['model'], 'm')
        self.assertEqual(self.request['messages'][0]['content'], self.content)  # input untouched
        obs_id = re.search(r'id: (obs_\w+)', projected['content']).group(1)
        got = json.loads(ctx.tools['obs_recall']({'id': obs_id, 'offset': 0}, session_id='s1'))
        self.assertIn('synthetic observation', got['content'])
        chunks, offset = [], 0
        for _ in range(20):
            page = json.loads(ctx.tools['obs_recall']({'id': obs_id, 'offset': offset}, session_id='s1'))
            chunks.append(page['content'].split('\n', 2)[2])
            if page['eof']:
                break
            offset = page['next_offset']
        else:
            self.fail('recall never reached eof')
        self.assertGreater(len(chunks), 1)
        self.assertEqual(''.join(chunks), self.content)
        other = json.loads(ctx.tools['obs_recall']({'id': obs_id}, session_id='s2'))
        self.assertNotIn('synthetic observation', other.get('content', ''))

    def test_send_counts_persist_across_requests(self):
        ctx = Ctx()
        register(ctx, SolPiConfig(observation_pack=True))
        request = {'messages': [self.request['messages'][0]]}
        results = [ctx.middleware['llm_request'](request=request, session_id='s1', api_request_id=str(i), **ROUTE) for i in range(3)]
        self.assertEqual([r is not None for r in results], [False, False, True])

    def test_disabled_or_malformed_requests_pass_through(self):
        ctx = Ctx()
        register(ctx, SolPiConfig())
        self.assertIsNone(ctx.middleware['llm_request'](request=self.request, session_id='s1'))
        self.assertFalse((self.home / 'sol-pi').exists())
        ctx = Ctx()
        register(ctx, SolPiConfig(observation_pack=True))
        for bad in (None, 'x', [], {'messages': []}):
            self.assertIsNone(ctx.middleware['llm_request'](request=bad, session_id='s1'))

    def test_staggered_observations_cut_over_together_and_retries_do_not_advance(self):
        ctx = Ctx()
        register(ctx, SolPiConfig(observation_pack=True))
        send = ctx.middleware['llm_request']
        first = self.request['messages'][0]
        second = dict(first, tool_call_id='c2')
        one, both = {'messages': [first]}, {'messages': [first, second]}
        options = {'session_id': 's1', **ROUTE}
        self.assertIsNone(send(one, api_request_id='1', **options))
        self.assertIsNone(send(one, api_request_id='1', **options))
        self.assertIsNone(send(both, api_request_id='2', **options))
        self.assertIsNone(send(both, api_request_id='3', **options))
        packed = send(both, api_request_id='4', **options)
        self.assertEqual(len(packed['request']['messages']), 2)
        self.assertTrue(all('[large tool result replaced' in m['content'] for m in packed['request']['messages']))
        self.assertEqual(send(both, api_request_id='4', **options), packed)
        self.assertIsNone(send(both, api_request_id='3', **options))
        self.assertEqual(both['messages'], [first, second])

    def test_remote_and_mid_size_results_stay_full(self):
        ctx = Ctx()
        register(ctx, SolPiConfig(observation_pack=True))
        send = ctx.middleware['llm_request']
        for i in range(8):
            self.assertIsNone(send(self.request, session_id='remote', api_request_id=str(i),
                                   **dict(ROUTE, base_url='https://example.invalid/v1')))
            small = dict(self.request['messages'][0], content='x' * (12 * 1024))
            self.assertIsNone(send({'messages': [small]}, session_id='small', api_request_id=str(i), **ROUTE))
        self.assertFalse(list(self.home.rglob('*.txt')))

    def test_explicit_zero_blocks_new_cutovers_without_reverting_existing_ones(self):
        from sol_pi_hermes.observation_pack import ledger_path, runtime_root_for_session

        ctx = Ctx()
        register(ctx, SolPiConfig(observation_pack=True))
        options = {'session_id': 's1', **ROUTE}
        send = ctx.middleware['llm_request']
        observe = ctx.middleware['llm_execution']
        packed = None
        for i in range(3):
            packed = send(self.request, api_request_id=str(i), **options)
        self.assertIsNotNone(packed)
        for usage in ({}, {'prompt_tokens_details': {'cached_tokens': 0}},
                      {'prompt_tokens_details': {'cached_tokens': 128}}):
            response = {'usage': usage}
            self.assertIs(observe(lambda: response, **options), response)
        second = dict(self.request['messages'][0], tool_call_id='c2')
        both = {'messages': [self.request['messages'][0], second]}
        for i in range(3, 10):
            out = send(both, api_request_id=str(i), **options)['request']['messages']
            self.assertEqual(out, [packed['request']['messages'][0], second])
        rows = [json.loads(line) for line in ledger_path(runtime_root_for_session('s1', self.home)).read_text().splitlines()]
        self.assertEqual([row['cache_read_tokens'] for row in rows if row['event'] == 'cache_usage'], [None, 0, 128])


if __name__ == '__main__':
    unittest.main()
