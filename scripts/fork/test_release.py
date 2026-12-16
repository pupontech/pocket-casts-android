import json
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import release_version
import sync_stable
import verify_apks


class ReleaseTests(unittest.TestCase):
    def test_versions_increase_with_rebuilds_and_upstream_updates(self):
        first = release_version.version(9472, "8.26", 20)
        rebuild = release_version.version(9472, "8.26", 21)
        update = release_version.version(9475, "8.26.3", 22)
        self.assertLess(9472, first[0])
        self.assertLess(first[0], rebuild[0])
        self.assertLess(rebuild[0], update[0])
        self.assertEqual(update[1], "8.26.3-fork.22")
        for run in (0, 10000):
            with self.assertRaises(ValueError):
                release_version.version(9475, "8.26.3", run)
        with self.assertRaises(ValueError):
            release_version.version(210001, "future", 1)

    def test_incomplete_release_is_not_silently_skipped(self):
        release = {"draft": False, "prerelease": False, "assets": [
            {"name": "Pocket-arm64-v8a.apk", "size": 1},
            {"name": "Pocket-universal.apk", "size": 1},
            {"name": "SHA256SUMS", "size": 1},
        ]}
        verify_apks.verify_release(release)
        release["assets"].pop()
        with self.assertRaises(ValueError):
            verify_apks.verify_release(release)

    def test_abi_inspection_reads_apk_contents(self):
        with tempfile.TemporaryDirectory() as temporary:
            apk = Path(temporary) / "test.apk"
            with zipfile.ZipFile(apk, "w") as archive:
                archive.writestr("lib/arm64-v8a/libtest.so", b"example")
                archive.writestr("AndroidManifest.xml", b"manifest")
            self.assertEqual(verify_apks.native_abis(apk), {"arm64-v8a"})


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.previous_cwd = Path.cwd()
        self.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.remote = self.root / "remote.git"
        self.checkout = self.root / "checkout"
        self.git = sync_stable.git
        self.run_git("init", "--initial-branch=main", str(self.source))
        os.chdir(self.source)
        self.identity()
        Path("base").write_text("base\n")
        self.commit("base")
        for branch, filename in zip(sync_stable.BRANCHES[:3], ("eink", "adskip", "minuspod")):
            self.git("checkout", "-B", branch, "main")
            Path(filename).write_text(filename)
            self.commit(filename)
        self.git("checkout", "-B", sync_stable.BRANCHES[3], "main")
        for branch in sync_stable.BRANCHES[:3]:
            self.git("merge", "--no-edit", branch)
        Path(".github").mkdir()
        Path(".github/placeholder").write_text("fork integration")
        self.commit("integration")
        self.run_git("clone", "--bare", str(self.source), str(self.remote))
        self.git("checkout", "main")
        Path("upstream").write_text("stable fix")
        self.commit("stable")
        self.git("tag", "8.26.3")
        self.run_git("clone", str(self.remote), str(self.checkout))
        os.chdir(self.checkout)
        self.identity()
        self.state = self.root / "state.json"

    def tearDown(self):
        os.chdir(self.previous_cwd)
        self.temporary.cleanup()

    @staticmethod
    def run_git(*args):
        subprocess.run(["git", *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def identity(self):
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "Test")

    def commit(self, message):
        self.git("add", ".")
        self.git("commit", "-m", message)

    def redirected_git(self, *args):
        args = [str(self.source) if arg == "https://github.com/Automattic/pocket-casts-android.git" else arg
                for arg in args]
        return self.git(*args)

    def prepare(self):
        with patch.object(sync_stable, "git", side_effect=self.redirected_git):
            sync_stable.prepare("origin", {"tag_name": "8.26.3"}, self.state)

    def remote_heads(self):
        return self.git("ls-remote", "--heads", "origin")

    def test_prepare_preserves_features_and_push_is_explicit_and_repeatable(self):
        original = self.remote_heads()
        self.prepare()
        self.assertEqual(self.remote_heads(), original)
        self.assertTrue(all(Path(name).exists() for name in ("eink", "adskip", "minuspod", "upstream")))
        state = json.loads(self.state.read_text())
        eink = state["prepared"][sync_stable.BRANCHES[0]]
        self.assertNotIn("adskip", self.git("ls-tree", "--name-only", eink))
        minuspod = state["prepared"][sync_stable.BRANCHES[2]]
        self.assertNotIn("eink", self.git("ls-tree", "--name-only", minuspod))
        self.assertNotIn("adskip", self.git("ls-tree", "--name-only", minuspod))
        sync_stable.push("origin", self.state)
        self.assertNotEqual(self.remote_heads(), original)
        pushed = self.remote_heads()
        for branch in sync_stable.BRANCHES:
            self.assertIn(f"refs/heads/{branch}", pushed)
        self.prepare()
        sync_stable.push("origin", self.state)
        self.assertEqual(self.remote_heads(), pushed)

    def test_conflicts_leave_remote_branches_unchanged(self):
        os.chdir(self.source)
        self.git("checkout", sync_stable.BRANCHES[0])
        Path("upstream").write_text("fork conflict")
        self.commit("conflict")
        self.git("push", str(self.remote), sync_stable.BRANCHES[0])
        os.chdir(self.checkout)
        original = self.remote_heads()
        with self.assertRaises(RuntimeError):
            self.prepare()
        self.assertEqual(self.remote_heads(), original)
        self.assertFalse(self.state.exists())

    def test_concurrent_update_rejects_atomic_push(self):
        self.prepare()
        os.chdir(self.source)
        self.git("checkout", sync_stable.BRANCHES[0])
        Path("concurrent").write_text("another update")
        self.commit("concurrent")
        self.git("push", str(self.remote), sync_stable.BRANCHES[0])
        os.chdir(self.checkout)
        original = self.remote_heads()
        with self.assertRaises(subprocess.CalledProcessError):
            sync_stable.push("origin", self.state)
        self.assertEqual(self.remote_heads(), original)

    def test_upstream_workflow_change_stops_before_push(self):
        os.chdir(self.source)
        self.git("checkout", "main")
        Path(".github/workflows").mkdir(parents=True)
        Path(".github/workflows/upstream.yml").write_text("name: upstream\n")
        self.commit("upstream workflow")
        self.git("tag", "-f", "8.26.3")
        os.chdir(self.checkout)
        original = self.remote_heads()
        with self.assertRaisesRegex(RuntimeError, "workflow permissions"):
            self.prepare()
        self.assertEqual(self.remote_heads(), original)
        self.assertFalse(self.state.exists())

    def test_prerelease_is_rejected(self):
        with self.assertRaises(ValueError):
            sync_stable.prepare("origin", {"tag_name": "8.27-rc1", "prerelease": True}, self.state)


if __name__ == "__main__":
    unittest.main()
