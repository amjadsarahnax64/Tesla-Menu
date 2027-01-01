"""Check the official repository and install approved fast-forward updates."""

import os
import subprocess
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from threading import Thread

ORIGIN = "https://github.com/amjadsarahnax64/Tesla-Menu"
ORIGIN_URLS = {
    ORIGIN.lower(), f"{ORIGIN.lower()}.git",
    "git@github.com:amjadsarahnax64/tesla-menu.git",
    "ssh://git@github.com/amjadsarahnax64/tesla-menu.git",
}
MAIN_REF = "refs/heads/main"


@dataclass(frozen=True)
class Update:
    installed: str
    latest: str

    @property
    def available(self):
        return self.latest != self.installed


def git(root, *args, timeout=None):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"}
    try:
        return subprocess.run(["git", *args], cwd=root, env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ValueError("GitHub did not respond in time. Try checking again.") from None
    except FileNotFoundError:
        raise ValueError("Install Git and use a clone of the official Tesla-Menu repository.") from None


def checkout_head(root):
    checkout = git(root, "rev-parse", "--show-toplevel")
    origin = git(root, "config", "--local", "--get-all", "remote.origin.url")
    branch = git(root, "symbolic-ref", "--quiet", "HEAD")
    if (checkout.returncode or Path(checkout.stdout.strip()).resolve() != root.resolve()
            or origin.returncode or origin.stdout.strip().lower() not in ORIGIN_URLS):
        raise ValueError("Updates require a clone of the official Tesla-Menu repository.")
    if branch.returncode or branch.stdout.strip() != MAIN_REF:
        raise ValueError("Switch to the main branch before checking for updates.")
    head = git(root, "rev-parse", "HEAD")
    if head.returncode:
        raise ValueError("Check out the main branch before checking for updates.")
    return head.stdout.strip()


def check_update(root):
    head = checkout_head(root)
    remote = git(root, "ls-remote", "--exit-code", "origin", MAIN_REF, timeout=10)
    fields = remote.stdout.split()
    if remote.returncode or len(fields) != 2 or fields[1] != MAIN_REF:
        raise ValueError("Could not check GitHub. Try again when the connection is available.")
    latest = fields[0]
    if len(latest) != 40 or any(char not in "0123456789abcdef" for char in latest):
        raise ValueError("GitHub returned an invalid commit reference.")
    if latest != head and git(root, "cat-file", "-e", f"{latest}^{{commit}}").returncode == 0:
        if git(root, "merge-base", "--is-ancestor", latest, head).returncode == 0:
            return Update(head, head)
        if git(root, "merge-base", "--is-ancestor", head, latest).returncode != 0:
            raise ValueError("Local main and GitHub have diverged. Resolve the branches before updating.")
    return Update(head, latest)


def background_check(root):
    result = Future()

    def check():
        try:
            result.set_result(check_update(root))
        except (OSError, ValueError) as error:
            result.set_exception(error)

    Thread(target=check, daemon=True).start()
    return result


def require_clean(root):
    status = git(root, "status", "--porcelain", "--untracked-files=all")
    if status.returncode or status.stdout:
        raise ValueError("Commit or stash local changes before installing the update.")


def install_update(root, update):
    if not update.available or checkout_head(root) != update.installed:
        raise ValueError("The local version changed. Check again before installing.")
    require_clean(root)
    fetched = git(root, "fetch", "--quiet", "--no-tags", "origin", MAIN_REF, timeout=45)
    if fetched.returncode:
        raise ValueError("Could not download the update from GitHub.")
    if git(root, "rev-parse", "FETCH_HEAD").stdout.strip() != update.latest:
        raise ValueError("GitHub changed since the check. Check again to approve the new version.")
    if checkout_head(root) != update.installed:
        raise ValueError("The local version changed. Check again before installing.")
    require_clean(root)
    if git(root, "merge", "--ff-only", "--no-overwrite-ignore", update.latest).returncode:
        raise ValueError("Git could not fast-forward the checkout. Check the branch and local files.")
