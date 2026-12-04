import unittest
from unittest.mock import patch

from sol_pi_hermes.config import SolPiConfig
from sol_pi_hermes.plugin import register


class Host:
    def __init__(self):
        self.tools = {}
        self.middleware = {}
        self.dispatched = []

    def register_tool(self, *, name, handler, **kwargs):
        self.tools[name] = handler

    def register_middleware(self, kind, callback):
        self.middleware[kind] = callback

    def dispatch_tool(self, *args, **kwargs):
        self.dispatched.append(args)
        raise AssertionError("Unexpected nested dispatch")


class ActionFusionHostSafeguardsTests(unittest.TestCase):
    def test_unprotected_nested_dispatch_is_not_exposed(self):
        for capability in (None, False, "true", 1, True):
            ctx = Host()
            if capability is not None:
                ctx.dispatch_tool_preserves_safeguards = capability
            if capability is True:
                ctx.dispatch_tool = None
            with patch("sol_pi_hermes.plugin.logger.warning") as warn:
                register(ctx, SolPiConfig(action_fusion=True))
            self.assertEqual(set(ctx.tools), {"obs_recall"}, f"host attestation: {capability!r}")
            self.assertIn("llm_request", ctx.middleware)
            self.assertEqual(ctx.dispatched, [])
            warn.assert_called_once()
            self.assertIn("Action Fusion disabled", warn.call_args.args[0])
            self.assertIn("safeguards", warn.call_args.args[0])
