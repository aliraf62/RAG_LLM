"""Exercise real Typer routing with synthetic answers and no saved session."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from typer.testing import CliRunner

from cli.commands import dispatch
from core.config.base_paths import PathValidationError, validate_safe_path
from core.config.paths import get_customer_config_dir, get_customer_root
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

    def test_customer_directory_with_spaces_and_containment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "Project Folder" / "customers"
            root.mkdir(parents=True)
            with patch("core.config.paths.CUSTOMERS_DIR", root):
                self.assertEqual(get_customer_root("shop_1"), root / "shop_1")
                self.assertEqual(get_customer_config_dir("shop_1"), root / "shop_1" / "config")
                with patch("main.run_chat_interface") as chat:
                    result = self.runner.invoke(app, ["chat", "--customer", "../other"])
                    self.assertEqual(result.exit_code, 2, result.output)
                    chat.assert_not_called()
            for path in (root / "bad name", root / ".." / "escape", root.parent / "other",
                         root / "bad" / ".." / "valid", root / "con.txt"):
                with self.subTest(path=path), self.assertRaises(PathValidationError):
                    validate_safe_path(path, root)

    def test_symlink_cannot_escape_customer_root(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "customers"
            root.mkdir()
            try:
                (root / "link").symlink_to(root.parent, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"Symlinks unavailable: {exc}")
            with self.assertRaises(PathValidationError):
                validate_safe_path(root / "link" / "outside", root)

    def test_retrieval_failure_returns_nonzero_without_exposing_internal_paths(self):
        # Run the real response adapter with only the heavyweight imports stubbed.
        dependencies = {name: Mock() for name in (
            "core.rag.context_formatter", "core.rag.conversation", "core.rag.prompt_manager",
            "core.rag.classify", "core.retrieval.retrieval", "core.pipeline.retrievers.base",
        )}
        with patch.dict("sys.modules", dependencies):
            from core.generation import rag_processor as processor
            response = processor.RAGResponse(answer="Index unavailable", documents=[],
                                             error="missing /fixture/private/index.faiss")
            with patch.object(processor, "classify_question", return_value={"domains": []}), \
                    patch.object(processor, "process_rag_request", return_value=response):
                for option in ([], ["--raw"]):
                    result = self.runner.invoke(app, ["query", "Discover", *option])
                    self.assertEqual(result.exit_code, 1, (result.exception, result.output))
                    self.assertIn("Index unavailable", result.output)
                    self.assertNotIn("/fixture/private", result.output)

    def test_direct_and_slash_queries_use_supported_options(self):
        with synthetic_processor() as ask:
            result = self.invoke(["query", "Discover", "--raw"])
            self.assertEqual(json.loads(result)["documents"], [{"content": "Fixture text"}])
            ask.assert_called_once_with(question="Discover", index_dir="", top_k=5)
            self.assertEqual(dispatch("/query --k 3 demo | Discover"), "Fixture answer")
            ask.assert_called_with(question="Discover", index_dir="demo", top_k=3)
