import os
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "plugins", "context-chain"))


class TestSetupStateMachine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["CONTEXT_CHAIN_HOME"] = self.tmp.name
        os.environ["CONTEXT_CHAIN_EMBED"] = "auto"
        os.environ["CONTEXT_CHAIN_AUTO_SETUP"] = "on"
        from context_chain import setup
        self.s = setup

    def tearDown(self):
        os.environ["CONTEXT_CHAIN_EMBED"] = "off"
        os.environ.pop("CONTEXT_CHAIN_AUTO_SETUP", None)
        self.tmp.cleanup()

    def test_fresh_install_starts(self):
        self.assertTrue(self.s.should_start())
        self.assertIn("not set up", self.s.describe())

    def test_opt_in_by_default(self):
        os.environ.pop("CONTEXT_CHAIN_AUTO_SETUP")
        self.assertFalse(self.s.should_start())
        self.assertIn("/context-chain:setup", self.s.describe())
        os.environ["CONTEXT_CHAIN_AUTO_SETUP"] = "on"
        os.environ["CONTEXT_CHAIN_EMBED"] = "off"
        self.assertFalse(self.s.should_start())
        os.environ["CONTEXT_CHAIN_EMBED"] = "auto"

    def test_ready_does_not_restart(self):
        self.s._write_state(status="ready", python=sys.executable, model="m")
        self.assertFalse(self.s.should_start())
        self.assertEqual(self.s.env_python()[0], sys.executable)
        self.assertIn("on (m)", self.s.describe())

    def test_running_lock_and_stale_lock(self):
        self.s._write_state(status="running")
        self.assertFalse(self.s.should_start())
        st = self.s.read_state()
        st["updated_at"] = time.time() - self.s.LOCK_STALE - 1
        self.s.state_path().write_text(__import__("json").dumps(st))
        self.assertTrue(self.s.should_start())

    def test_failure_backoff_then_give_up(self):
        self.s._write_state(status="failed", failures=1, error="x")
        self.assertFalse(self.s.should_start())  # inside the 1h backoff
        with mock.patch.object(self.s.time, "time", return_value=time.time() + 3601):
            self.assertTrue(self.s.should_start())
        self.s._write_state(status="failed", failures=4, error="x")
        with mock.patch.object(self.s.time, "time", return_value=time.time() + 10 ** 7):
            self.assertFalse(self.s.should_start())
        self.assertIn("Keyword search", self.s.describe())

    def test_failed_run_records_failure_and_keeps_keyword_mode(self):
        with mock.patch.object(self.s, "_make_env", side_effect=RuntimeError("no network")):
            st = self.s.run("some/model")
        self.assertEqual(st["status"], "failed")
        self.assertEqual(st["failures"], 1)
        self.assertIsNone(self.s.env_python())

    def test_session_start_launches_setup_once(self):
        from context_chain import hooks
        with mock.patch.object(self.s.subprocess, "Popen") as popen:
            popen.return_value.pid = 123
            cwd = os.path.join(self.tmp.name, "p")
            os.makedirs(cwd)
            with mock.patch("context_chain.embed.embed", return_value=None):
                hooks.session_start({"session_id": "a", "cwd": cwd, "source": "startup"})
                hooks.session_start({"session_id": "b", "cwd": cwd, "source": "startup"})
            self.assertEqual(popen.call_count, 1)
            self.assertIn("setup", popen.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
