import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "plugins", "context-chain")
sys.path.insert(0, ROOT)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["CONTEXT_CHAIN_HOME"] = self.tmp.name
        os.environ["CONTEXT_CHAIN_EMBED"] = "off"
        os.environ.pop("CONTEXT_CHAIN", None)
        self.cwd = os.path.join(self.tmp.name, "proj")
        os.makedirs(self.cwd)
        from context_chain import hooks
        self.hooks = hooks

    def tearDown(self):
        self.tmp.cleanup()

    def say(self, sid, prompt, reply="ok, done."):
        out = self.hooks.user_prompt_submit({"session_id": sid, "cwd": self.cwd, "prompt": prompt})
        self.hooks.stop({"session_id": sid, "cwd": self.cwd, "last_assistant_message": reply})
        return json.loads(out)["hookSpecificOutput"]["additionalContext"] if out else ""

    def compact(self, sid, summary="Summary of earlier work."):
        pre = self.hooks.pre_compact({"session_id": sid, "cwd": self.cwd})
        self.hooks.post_compact({"session_id": sid, "cwd": self.cwd, "compact_summary": summary})
        start = self.hooks.session_start({"session_id": sid, "cwd": self.cwd, "source": "compact"})
        return pre, json.loads(start)["hookSpecificOutput"]["additionalContext"] if start else ""

    def store(self):
        from context_chain.store import Store
        return Store.for_project(self.cwd)


class TestInstructions(unittest.TestCase):
    def test_extract(self):
        from context_chain.text import extract_instructions as ex
        self.assertEqual(ex("Always use tabs for indentation in this repo."),
                         ["Always use tabs for indentation in this repo."])
        self.assertEqual(ex("Can you always use tabs?"), [])
        self.assertEqual(ex("Don't worry about the tests."), [])
        self.assertEqual(ex("Fix the bug in parser.py"), [])
        self.assertTrue(ex("From now on, prefix test files with spec_."))
        self.assertTrue(ex("Never edit files under vendor/."))

    def test_supersession(self):
        from context_chain.store import Store
        from context_chain import instructions as I
        with tempfile.TemporaryDirectory() as d:
            s = Store(os.path.join(d, "x.db"))
            a = I.add(s, "Always use tabs for indentation.")
            dup = I.add(s, "Always use tabs for indentation!")
            self.assertEqual(dup["status"], "duplicate")
            b = I.add(s, "Actually, use 4 spaces for indentation instead.")
            self.assertEqual(b["superseded"], [a["id"]])
            I.add(s, "Never commit directly to main.")
            texts = [i["text"] for i in I.active(s)]
            self.assertEqual(len(texts), 2)
            self.assertNotIn("Always use tabs for indentation.", texts)


class TestHooks(Base):
    def test_nothing_injected_before_compaction(self):
        self.say("s1", "Always run make lint before you say a task is done.")
        for i in range(5):
            self.assertEqual(self.say("s1", f"please refactor module {i} for readability"), "")

    def test_instructions_survive_compaction(self):
        self.say("s1", "Always run make lint before you say a task is done.")
        self.say("s1", "Never edit files under vendor/.")
        for i in range(10):
            self.say("s1", f"refactor module_{i} for readability", f"refactored module_{i}")
        pre, start = self.compact("s1")
        self.assertIn("make lint", pre)
        self.assertIn("make lint", start)
        self.assertIn("vendor/", start)
        # a prompt about vendor files gets the relevant rule again
        ctx = self.say("s1", "update the json library in vendor/ to the new version")
        self.assertIn("Never edit files under vendor/", ctx)

    def test_recall_of_decision_after_compaction(self):
        self.say("s1", "The staging database runs on port 5433, not the default.",
                 "Noted: staging DB port is 5433.")
        for i in range(12):
            self.say("s1", f"write unit tests for handler_{i}", f"added tests for handler_{i}")
        self.compact("s1")
        ctx = self.say("s1", "connect to the staging database and run the migration")
        self.assertIn("5433", ctx)
        # same chunk is not re-injected on the very next related prompt
        ctx2 = self.say("s1", "the staging database migration failed, retry it")
        self.assertNotIn("turn 1 ·", ctx2)

    def test_generic_prompt_recalls_nothing(self):
        sfx = " Give a thorough answer with a short code example for the docs."
        for topic in ["generators", "deques", "connection pooling", "race conditions",
                      "reverse proxies", "lock files", "memoisation", "indexes"]:
            self.say("s1", "Explain " + topic + "." + sfx, "Here is an example with code for the docs.")
        self.compact("s1")
        ctx = self.say("s1", "Explain python decorators." + sfx)
        self.assertNotIn("Recalled", ctx)

    def test_turns_in_context_are_not_recalled(self):
        self.say("s1", "The staging database runs on port 5433.")
        ctx = self.say("s1", "connect to the staging database")
        self.assertNotIn("5433", ctx)

    def test_cross_session_recall_and_instructions(self):
        self.say("old", "Never edit files under vendor/.")
        self.say("old", "We chose JWT with RS256 for the auth service tokens.", "Agreed, RS256 JWT.")
        start = self.hooks.session_start({"session_id": "new", "cwd": self.cwd, "source": "startup"})
        self.assertIn("vendor/", start)
        ctx = self.say("new", "which signing algorithm do the auth service tokens use?")
        self.assertIn("RS256", ctx)

    def test_supersession_reaches_injection(self):
        self.say("s1", "Always use tabs for indentation.")
        self.say("s1", "Actually, use 4 spaces for indentation instead.")
        _, start = self.compact("s1")
        self.assertIn("4 spaces", start)
        self.assertNotIn("tabs", start)

    def test_threads_chain(self):
        self.say("s1", "set up JWT auth middleware for the api", "added auth middleware with JWT")
        self.say("s1", "add refresh tokens to the JWT auth middleware", "refresh tokens added")
        self.say("s1", "now style the landing page hero with css grid", "hero styled")
        s = self.store()
        rows = s.db.execute("SELECT thread_id, text FROM turns WHERE role='user' ORDER BY id").fetchall()
        self.assertEqual(rows[0]["thread_id"], rows[1]["thread_id"])
        self.assertNotEqual(rows[0]["thread_id"], rows[2]["thread_id"])
        chain = s.db.execute("SELECT id, prev_id FROM turns ORDER BY id").fetchall()
        for a, b in zip(chain, chain[1:]):
            self.assertEqual(b["prev_id"], a["id"])

    def test_disabled(self):
        os.environ["CONTEXT_CHAIN"] = "off"
        self.assertIsNone(self.hooks.user_prompt_submit(
            {"session_id": "s", "cwd": self.cwd, "prompt": "Always use tabs."}))
        os.environ.pop("CONTEXT_CHAIN")

    def test_hook_never_raises(self):
        import subprocess
        script = os.path.join(ROOT, "scripts", "cc.py")
        r = subprocess.run([sys.executable, script, "hook", "UserPromptSubmit"],
                           input="not json", capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)


class TestEmbeddings(Base):
    def test_daemon_roundtrip_with_hash_model(self):
        import subprocess, time
        os.environ["CONTEXT_CHAIN_EMBED"] = "auto"
        os.environ["CONTEXT_CHAIN_EMBED_MODEL"] = "hash"
        from context_chain import embed
        script = os.path.join(ROOT, "scripts", "cc.py")
        p = subprocess.Popen([sys.executable, script, "daemon"], env=os.environ.copy())
        try:
            for _ in range(50):
                if embed.sock_path().exists():
                    break
                time.sleep(0.05)
            v = embed.embed(["hello world"], spawn=False)
            self.assertEqual(len(v[0]), 256)
            self.say("s1", "We store user avatars in the S3 bucket named media-prod.")
            for i in range(6):
                self.say("s1", f"tweak button colour {i}")
            self.compact("s1")
            ctx = self.say("s1", "where are user avatars stored")
            self.assertIn("media-prod", ctx)
            self.assertGreater(self.store().stats()["embedded"], 0)
        finally:
            p.terminate()
            os.environ["CONTEXT_CHAIN_EMBED"] = "off"
            os.environ.pop("CONTEXT_CHAIN_EMBED_MODEL")


if __name__ == "__main__":
    unittest.main()
