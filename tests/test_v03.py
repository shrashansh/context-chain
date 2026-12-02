import json
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from test_core import Base, ROOT  # noqa: E402


class TestV03(Base):
    def tool(self, sid, tool, tool_input, response=None, failure=None):
        data = {"session_id": sid, "cwd": self.cwd, "tool_name": tool, "tool_input": tool_input,
                "hook_event_name": "PostToolUseFailure" if failure else "PostToolUse",
                "tool_response": response or {}}
        if failure:
            data["error"] = failure
        self.hooks.post_tool_use(data)

    def test_decisions_are_memories_and_recalled_compactly(self):
        self.say("s1", "FYI: the staging Postgres database runs on port 5433, not 5432.")
        start = self.hooks.session_start({"session_id": "s2", "cwd": self.cwd, "source": "startup"})
        ctx = json.loads(start)["hookSpecificOutput"]["additionalContext"]
        self.assertIn("Project decisions", ctx)
        self.assertIn("5433", ctx)
        self.assertLess(len(ctx), 600)

    def test_distilled_recall_is_one_sentence(self):
        long = ("We spent a while on this. " * 10 + "The avatar images are resized by the thumbor "
                "service before upload. " + "Unrelated filler sentence here. " * 10)
        self.say("old", "how are avatars processed?", long)
        ctx = self.say("new", "where does thumbor resize avatar images")
        self.assertIn("thumbor", ctx)
        recalled = [l for l in ctx.splitlines() if l.startswith("- (")]
        self.assertTrue(recalled)
        self.assertTrue(all(len(l) < 300 for l in recalled))
        self.assertNotIn("Unrelated filler", ctx)

    def test_failed_command_becomes_attempt_memory(self):
        self.say("s1", "deploy the app")
        self.tool("s1", "Bash", {"command": "make deploy"}, failure="make: *** [deploy] Error 1: permission denied")
        self.tool("s1", "Edit", {"file_path": os.path.join(self.cwd, "app.py")})
        s = self.store()
        rows = s.db.execute("SELECT tool, ok FROM actions ORDER BY id").fetchall()
        self.assertEqual([(r["tool"], r["ok"]) for r in rows], [("Bash", 0), ("Edit", 1)])
        ctx = self.say("s2", "run make deploy again")
        self.assertIn("Tried earlier", ctx)
        self.assertIn("permission denied", ctx)

    def test_precompact_anchors_files_and_failures(self):
        self.say("s1", "Never edit files under vendor/.")
        self.tool("s1", "Edit", {"file_path": os.path.join(self.cwd, "src", "auth.py")})
        self.tool("s1", "Bash", {"command": "pytest -x"}, response={"exit_code": 1, "stderr": "FAILED test_login"})
        pre = self.hooks.pre_compact({"session_id": "s1", "cwd": self.cwd})
        self.assertIn("src/auth.py", pre)
        self.assertIn("pytest -x", pre)
        self.assertIn("vendor/", pre)
        _, start = self.compact("s1")
        self.assertIn("src/auth.py", start)

    def test_secrets_are_redacted_before_storage(self):
        self.say("s1", "use the key AKIAABCDEFGHIJKLMNOP and password=hunter2secret for staging")
        self.tool("s1", "Bash", {"command": "curl -H 'Authorization: token ghp_abcdefghijklmnopqrstuvwxyz1234' x"})
        s = self.store()
        blob = " ".join(r[0] for r in s.db.execute("SELECT text FROM turns")) + \
            " ".join(r[0] for r in s.db.execute("SELECT target FROM actions"))
        self.assertNotIn("AKIAABCDEFGHIJKLMNOP", blob)
        self.assertNotIn("hunter2secret", blob)
        self.assertNotIn("ghp_abcdefghijklmnopqrstuvwxyz1234", blob)
        self.assertIn("[REDACTED]", blob)

    def test_stale_memory_is_flagged(self):
        path = os.path.join(self.cwd, "config", "settings.yaml")
        os.makedirs(os.path.dirname(path))
        open(path, "w").close()
        self.say("s1", "FYI: feature flags are read from config/settings.yaml in this repo.")
        os.remove(path)
        start = self.hooks.session_start({"session_id": "s2", "cwd": self.cwd, "source": "startup"})
        self.assertIn("may be stale", start)

    def test_why_reports_injections_and_tokens(self):
        self.say("s1", "Always run make lint before you say a task is done.")
        self.hooks.session_start({"session_id": "s2", "cwd": self.cwd, "source": "startup"})
        script = os.path.join(ROOT, "scripts", "cc.py")
        out = subprocess.run([sys.executable, script, "why"], cwd=self.cwd, capture_output=True,
                             text=True, env=os.environ.copy()).stdout
        self.assertIn("SessionStart:startup", out)
        self.assertIn("tokens", out)
        self.assertIn("make lint", out)

    def test_remember_and_edit_commands(self):
        script = os.path.join(ROOT, "scripts", "cc.py")
        run = lambda *a: subprocess.run([sys.executable, script, *a], cwd=self.cwd, capture_output=True,  # noqa: E731
                                        text=True, env=os.environ.copy()).stdout
        self.assertIn("as a decision", run("remember", "The payments service lives in services/pay."))
        self.assertIn("as a rule", run("remember", "Never deploy on Fridays."))
        self.assertIn("Updated #1", run("edit", "1 The payments service lives in services/payments."))
        self.assertIn("services/payments", run("show"))

    def test_per_prompt_injection_stays_small(self):
        for i in range(8):
            self.say("old", f"Decision {i}: we use redis_{i} for cache shard {i}.", f"Noted shard {i}.")
        ctx = self.say("new", "which redis do we use for cache shard 3 and shard 5")
        self.assertLess(len(ctx), 2000)


if __name__ == "__main__":
    unittest.main()
