"""Exercise real Typer routing with synthetic answers and no saved session."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from typer.testing import CliRunner

from cli.commands import dispatch
from main import app


@dataclass
class Document:
    content: str


@contextmanager
def synthetic_processor():
    module = ModuleType("core.generation.rag_processor")
    module.process_rag_query = Mock(return_value={
        "answer": "Fixture answer", "documents": [Document("Fixture text")],
    })
    module.format_rag_response = lambda response: response["answer"]
    with patch.dict("sys.modules", {module.__name__: module}):
        yield module.process_rag_query


class EntryPointTests(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()
        restore = patch("main.restore_session_from_file")
        self.restore = restore.start()
        self.addCleanup(restore.stop)

    def invoke(self, args, user_input=""):
        result = self.runner.invoke(app, args, input=user_input)
        self.assertEqual(result.exit_code, 0, (result.exception, result.output))
        return result.output

    def test_help_and_ping_do_not_restore_credentials(self):
        self.assertIn("chat", self.invoke(["--help"]))
        self.assertIn("pong", self.invoke(["ping"]))
        self.restore.assert_not_called()
        self.assertIn("pong", self.invoke(["cli", "ping"]))

    def test_default_chat_exits_without_a_query_or_index(self):
        with synthetic_processor() as ask:
            self.invoke([], "/exit\n")
            ask.assert_not_called()
        self.restore.assert_called_once_with()

    def test_chat_options_reach_the_processor(self):
        with synthetic_processor() as ask:
            output = self.invoke(["chat", "--top-k", "2", "--index-dir", "demo"],
                                 "Question?\n/exit\n")
            self.assertIn("Fixture answer", output)
            self.assertEqual(ask.call_args.kwargs["index_dir"], "demo")
            self.assertEqual(ask.call_args.kwargs["top_k"], 2)

    def test_invalid_customer_stops_before_chat(self):
        with patch("main.customer_service.load_customer", return_value=False), \
                patch("main.run_chat_interface") as chat:
            result = self.runner.invoke(app, ["chat", "--customer", "missing"])
            self.assertEqual(result.exit_code, 2, result.output)
            chat.assert_not_called()

    def test_direct_and_slash_queries_use_supported_options(self):
        with synthetic_processor() as ask:
            result = self.invoke(["query", "Discover", "--raw"])
            self.assertEqual(json.loads(result)["documents"], [{"content": "Fixture text"}])
            ask.assert_called_once_with(question="Discover", index_dir="", top_k=5)
            self.assertEqual(dispatch("/query --k 3 demo | Discover"), "Fixture answer")
            ask.assert_called_with(question="Discover", index_dir="demo", top_k=3)
