"""Prepare stable upstream merges in a disposable checkout, then push after validation."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


BRANCHES = ("feature/e-ink-theme", "feature/local-ad-skipping", "feature/minuspod", "personal/daily-driver")
THEME = "modules/services/ui/src/main/java/au/com/shiftyjelly/pocketcasts/ui/theme/ThemeColor.kt"
MARKER = Path(".github/fork-upstream.json")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def merge(ref, tag):
    result = subprocess.run(["git", "merge", "--no-ff", "--no-edit", "-m",
                             f"Merge stable {tag}: {ref} [skip ci]", ref])
    if result.returncode == 0:
        return
    conflicts = git("diff", "--name-only", "--diff-filter=U").splitlines()
    # This is a merge (not a rebase): theirs is the incoming upstream/theme tree.
    if conflicts == [THEME]:
        git("checkout", "--theirs", "--", THEME)
        subprocess.run([sys.executable, "scripts/themes/apply_eink_theme_colors.py"], check=True)
        git("add", "--", THEME)
        git("commit", "--no-edit")
        return
    raise RuntimeError(f"Merge needs review; nothing was pushed. Conflicts: {conflicts}")


def prepare(remote, release, state_path):
    if git("status", "--porcelain"):
        raise RuntimeError("Use a clean disposable checkout for stable synchronization")
    tag = release["tag_name"]
    if release.get("draft") or release.get("prerelease") or not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", tag):
        raise ValueError(f"Not a stable version tag: {tag!r}")
    git("fetch", "https://github.com/Automattic/pocket-casts-android.git",
        f"+refs/tags/{tag}:refs/fork-upstream/stable")
    stable = git("rev-parse", "refs/fork-upstream/stable^{commit}")
    # Fetch heads explicitly: checkout must not depend on the runner's default refspec.
    git("fetch", remote, *[f"refs/heads/{branch}:refs/remotes/{remote}/{branch}" for branch in BRANCHES])
    originals = {branch: git("rev-parse", f"{remote}/{branch}") for branch in BRANCHES}
    prepared = {}
    for index, branch in enumerate(BRANCHES):
        git("checkout", "-B", f"automation/stable-{index}", originals[branch])
        merge(stable, tag)
        if branch == "personal/daily-driver":
            for feature in BRANCHES[:3]:
                merge(prepared[feature], tag)
            MARKER.write_text(json.dumps({"tag": tag, "sha": stable}, indent=2) + "\n", encoding="utf-8")
            git("add", "--", str(MARKER))
            if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode:
                git("commit", "-m", f"Record stable upstream {tag} [skip ci]")
        prepared[branch] = git("rev-parse", "HEAD")
        changed_workflows = git("diff", "--name-only", originals[branch], prepared[branch], "--", ".github/workflows")
        if changed_workflows:
            raise RuntimeError("Upstream workflow changes need a manual merge with workflow permissions; nothing was pushed: "
                               + changed_workflows)
    state_path.write_text(json.dumps({"tag": tag, "sha": stable, "originals": originals,
                                      "prepared": prepared}, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared stable {tag}; remote branches are unchanged until checks pass.")


def push(remote, state_path):
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked build changes must be restored before pushing")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if git("rev-parse", "HEAD") != state["prepared"]["personal/daily-driver"]:
        raise RuntimeError("Validated integration commit changed before publication")
    # Normal (never forced), atomic push: concurrent branch changes reject the update.
    git("push", "--atomic", remote,
        *[f"{state['prepared'][branch]}:refs/heads/{branch}" for branch in BRANCHES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "push"))
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--release-json", type=Path)
    parser.add_argument("--state", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.remote, json.loads(args.release_json.read_text(encoding="utf-8")), args.state)
    else:
        push(args.remote, args.state)


if __name__ == "__main__":
    main()
