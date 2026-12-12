"""CPU checks of the optional service launcher. No real library is built or loaded."""
import os
from pathlib import Path
from subprocess import CalledProcessError
import unittest
from unittest.mock import patch

from . import server


class LaunchTests(unittest.TestCase):
    def launch(self, command, cwd, check):
        self.assertTrue(check)
        self.assertEqual(command[0], "/bin/bash")
        self.assertEqual(Path(command[1]), Path(__file__).resolve().with_name("build.sh"))
        self.assertEqual(list(Path(cwd).iterdir()), [])
        self.library = Path(cwd) / "erf_gelu.so"
        self.library.touch()

    @patch.dict(os.environ, {"NEDO_BACKEND": "ascend"}, clear=True)
    def test_library_is_private_and_removed_after_shutdown(self):
        with (patch.object(server.subprocess, "run", side_effect=self.launch),
              patch.object(server, "create_app") as create_app,
              patch.object(server.uvicorn, "Server") as instance):
            def check_running():
                self.assertTrue(self.library.is_file())
                if os.name == "posix":
                    self.assertFalse(self.library.parent.stat().st_mode & 0o077)
                factory = create_app.call_args.kwargs["engine_factory"]
                self.assertEqual(factory.func, server.build_engine)
                self.assertEqual(factory.args, (self.library,))

            instance.return_value.run.side_effect = check_running
            instance.return_value.started = True
            server.main()
            self.assertFalse(self.library.parent.exists())
            config = instance.call_args.args[0]
            self.assertFalse(config.proxy_headers)
            self.assertFalse(config.access_log)
            self.assertEqual(config.workers, 1)

    @patch.dict(os.environ, {"NEDO_BACKEND": "ascend"}, clear=True)
    def test_compiler_failure_prevents_start(self):
        with (patch.object(server.subprocess, "run", side_effect=CalledProcessError(1, "build.sh")),
              patch.object(server, "create_app") as create_app):
            with self.assertRaises(CalledProcessError):
                server.main()
            create_app.assert_not_called()

    @patch.dict(os.environ, {"NEDO_BACKEND": "ascend"}, clear=True)
    def test_empty_build_prevents_start(self):
        with patch.object(server.subprocess, "run"), self.assertRaisesRegex(ValueError, "locally built"):
            server.main()

    @patch.dict(os.environ, {"NEDO_BACKEND": "cuda"}, clear=True)
    def test_wrong_backend_rejected_before_build(self):
        with patch.object(server.subprocess, "run") as build:
            with self.assertRaisesRegex(ValueError, "Ascend"):
                server.main()
            build.assert_not_called()

    @patch.dict(os.environ, {"NEDO_BACKEND": "ascend", "NEDO_HOST": "0.0.0.0"}, clear=True)
    def test_require_token_before_build(self):
        with patch.object(server.subprocess, "run") as build:
            with self.assertRaisesRegex(ValueError, "API_TOKEN"):
                server.main()
            build.assert_not_called()

    def test_requires_graph_and_tested_chip(self):
        for graph, name in ((False, "Ascend910_9362"), (True, "unknown")):
            with self.subTest(graph=graph, device=name), patch.object(server, "Engine") as engine:
                engine.return_value.use_graph = graph
                engine.return_value.name = name
                with self.assertRaisesRegex(RuntimeError, "Ascend910_9362"):
                    server.build_engine(Path("never-loaded.so"))


if __name__ == "__main__":
    unittest.main()
