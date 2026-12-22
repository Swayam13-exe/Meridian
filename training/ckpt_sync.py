"""
training/ckpt_sync.py
======================
Moves a training run between machines through a PRIVATE Hugging Face repo, so a run that was
started on one free GPU service (Colab) can be continued on another (Kaggle) and handed back.

What travels:
  <run>/checkpoints/global_step_N/    the newest complete checkpoint (weights, optimizer, LoRA adapter)
  <run>/checkpoints/latest_checkpointed_iteration.txt   which step that is
  <run>/train.log                     the console log the summarizer reads

Commands (HF_TOKEN must be set in the environment, with write access; it is never printed):
  push   upload the newest local checkpoint and the log
  pull   download the newest checkpoint and the log, if the hub is ahead of this machine
  watch  push whenever a new checkpoint appears; used in the background during training

The run folder's name is the run's name on the hub, e.g. .../grpo_poc15 is stored as grpo_poc15/.

Safety rules, because the failure mode here is silently losing hours of training:
  - The tracker file is uploaded LAST, and older remote checkpoints are deleted only after it,
    so an upload that is cut off never leaves the hub pointing at a half-written checkpoint.
  - push refuses to replace a newer checkpoint on the hub with an older local one.
  - pull never replaces a newer local checkpoint with an older one, and it fails loudly (exit 4)
    when the repo cannot be found, so a mistyped repo name cannot turn into a fresh start from step 0.
  - A log that is shorter than the one on the hub is saved next to it (train.log.<time>) instead
    of overwriting it, and pull keeps whichever copy of the log is longer.

Usage:
    python training/ckpt_sync.py push  --run-dir <CKPT_ROOT>/grpo_poc15 --repo <user>/meridian-poc15-runs
    python training/ckpt_sync.py pull  --run-dir <CKPT_ROOT>/grpo_poc15 --repo <user>/meridian-poc15-runs
    python training/ckpt_sync.py watch --run-dir <CKPT_ROOT>/grpo_poc15 --repo <user>/meridian-poc15-runs --interval 180
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from typing import List, Optional

TRACKER = "latest_checkpointed_iteration.txt"

EXIT_OK = 0
EXIT_NO_TOKEN = 1
EXIT_REMOTE_AHEAD = 2
EXIT_BAD_DOWNLOAD = 3
EXIT_REPO_MISSING = 4


class RepoMissing(Exception):
    """The hub repo does not exist or this token cannot see it."""


# ---------------------------------------------------------------- local helpers

def read_local_step(run_dir: str) -> Optional[int]:
    """The step the local tracker names, if that checkpoint folder is really there."""
    tracker = os.path.join(run_dir, "checkpoints", TRACKER)
    if not os.path.isfile(tracker):
        return None
    try:
        step = int(open(tracker, encoding="utf-8").read().strip())
    except ValueError:
        return None
    if os.path.isdir(os.path.join(run_dir, "checkpoints", f"global_step_{step}")):
        return step
    return None


def run_name(run_dir: str) -> str:
    return os.path.basename(os.path.normpath(run_dir))


def write_tracker(run_dir: str, step: int) -> None:
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    tmp = os.path.join(ckpt_dir, TRACKER + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(str(step))
    os.replace(tmp, os.path.join(ckpt_dir, TRACKER))


def remote_step(hub, name: str) -> Optional[int]:
    text = hub.read_text(f"{name}/checkpoints/{TRACKER}")
    if text is None:
        return None
    try:
        return int(text.strip())
    except ValueError:
        return None


# ---------------------------------------------------------------- the real hub (Hugging Face)

class HubClient:
    """The few Hugging Face calls this tool needs, in one place so the tests can replace them."""

    def __init__(self, repo: str, token: str):
        from huggingface_hub import HfApi

        self.repo = repo
        self.token = token
        self.api = HfApi(token=token)
        try:
            from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
        except ImportError:                               # older huggingface_hub
            from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError
        self._not_found = (EntryNotFoundError,)
        self._repo_missing = (RepositoryNotFoundError,)

    def ensure_repo(self) -> None:
        self.api.create_repo(self.repo, private=True, exist_ok=True)

    def read_text(self, path: str) -> Optional[str]:
        from huggingface_hub import hf_hub_download

        try:
            local = hf_hub_download(repo_id=self.repo, filename=path, token=self.token, force_download=True)
        except self._repo_missing as e:
            raise RepoMissing(str(e))
        except self._not_found:
            return None
        with open(local, encoding="utf-8") as f:
            return f.read()

    def size(self, path: str) -> Optional[int]:
        try:
            infos = self.api.get_paths_info(self.repo, [path])
        except self._repo_missing as e:
            raise RepoMissing(str(e))
        except self._not_found:
            return None
        return infos[0].size if infos else None

    def upload_text(self, text: str, path: str) -> None:
        self.api.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo=path, repo_id=self.repo,
                             commit_message=f"sync {path}")

    def upload_file(self, local_path: str, path: str) -> None:
        self.api.upload_file(path_or_fileobj=local_path, path_in_repo=path, repo_id=self.repo,
                             commit_message=f"sync {path}")

    def upload_folder(self, local_dir: str, path: str) -> None:
        self.api.upload_folder(folder_path=local_dir, path_in_repo=path, repo_id=self.repo,
                               commit_message=f"sync {path}")

    def list_subfolders(self, path: str) -> List[str]:
        try:
            items = list(self.api.list_repo_tree(self.repo, path_in_repo=path, recursive=False))
        except self._not_found:
            return []
        return [os.path.basename(i.path) for i in items if type(i).__name__ == "RepoFolder"]

    def delete_folder(self, path: str) -> None:
        self.api.delete_folder(path_in_repo=path, repo_id=self.repo, commit_message=f"remove {path}")

    def download_folder(self, path: str, dest_parent: str) -> None:
        """Download <path> from the hub into <dest_parent>/<last part of path>."""
        from huggingface_hub import snapshot_download

        stage = os.path.join(dest_parent, ".hf_stage")
        shutil.rmtree(stage, ignore_errors=True)
        snapshot_download(repo_id=self.repo, allow_patterns=[path + "/*"], local_dir=stage, token=self.token)
        src = os.path.join(stage, path)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"{path} was not found on the hub")
        dest = os.path.join(dest_parent, os.path.basename(path))
        shutil.rmtree(dest, ignore_errors=True)
        shutil.move(src, dest)
        shutil.rmtree(stage, ignore_errors=True)

    def download_file(self, path: str, local_path: str) -> None:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(repo_id=self.repo, filename=path, token=self.token, force_download=True)
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        shutil.copyfile(cached, local_path)


def make_hub(repo: str, token: str):
    return HubClient(repo, token)


# ---------------------------------------------------------------- the three operations

def push_log(run_dir: str, hub, name: str) -> None:
    local = os.path.join(run_dir, "train.log")
    if not os.path.isfile(local):
        return
    remote_size = hub.size(f"{name}/train.log")
    local_size = os.path.getsize(local)
    if remote_size is None or remote_size <= local_size:
        hub.upload_file(local, f"{name}/train.log")
    else:
        alt = f"{name}/train.log.{int(time.time())}"
        print(f"[sync] the log on the hub is longer than this machine's ({remote_size} vs {local_size} bytes); "
              f"saving this one as {alt} instead of overwriting it")
        hub.upload_file(local, alt)


def push(run_dir: str, hub) -> int:
    name = run_name(run_dir)
    step = read_local_step(run_dir)
    if step is None:
        print(f"[sync] no complete checkpoint in {run_dir}; nothing to push")
        return EXIT_OK
    hub.ensure_repo()
    remote = remote_step(hub, name)
    if remote is not None and remote > step:
        print(f"[sync] the hub already has step {remote}, newer than this machine's step {step}; not pushing")
        return EXIT_REMOTE_AHEAD
    if remote is None or remote < step:
        folder = f"global_step_{step}"
        print(f"[sync] uploading {name}/{folder} ...")
        hub.upload_folder(os.path.join(run_dir, "checkpoints", folder), f"{name}/checkpoints/{folder}")
        hub.upload_text(str(step), f"{name}/checkpoints/{TRACKER}")           # last: this is what makes it current
        for sub in hub.list_subfolders(f"{name}/checkpoints"):
            if sub.startswith("global_step_") and sub != folder:
                hub.delete_folder(f"{name}/checkpoints/{sub}")
        print(f"[sync] pushed step {step}")
    else:
        print(f"[sync] the hub already has step {step}")
    push_log(run_dir, hub, name)
    return EXIT_OK


def pull(run_dir: str, hub) -> int:
    name = run_name(run_dir)
    try:
        remote = remote_step(hub, name)
    except RepoMissing as e:
        print(f"[sync] cannot find the hub repo, or this token cannot see it: {e}")
        return EXIT_REPO_MISSING
    if remote is None:
        print(f"[sync] the hub has no checkpoint for {name}; nothing to pull")
        return EXIT_OK
    os.makedirs(run_dir, exist_ok=True)
    local = read_local_step(run_dir)
    if local is None or local < remote:
        folder = f"global_step_{remote}"
        stage = os.path.join(run_dir, ".sync_tmp")
        shutil.rmtree(stage, ignore_errors=True)
        os.makedirs(stage)
        print(f"[sync] downloading {name}/{folder} ...")
        hub.download_folder(f"{name}/checkpoints/{folder}", stage)
        got = os.path.join(stage, folder)
        if not os.path.isdir(got) or not any(files for _, _, files in os.walk(got)):
            shutil.rmtree(stage, ignore_errors=True)
            print(f"[sync] the download of {folder} came back empty; not touching the local run")
            return EXIT_BAD_DOWNLOAD
        ckpt_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        dest = os.path.join(ckpt_dir, folder)
        shutil.rmtree(dest, ignore_errors=True)
        shutil.move(got, dest)
        write_tracker(run_dir, remote)                                      # last, as on the way up
        shutil.rmtree(stage, ignore_errors=True)
        print(f"[sync] now at step {remote}")
    elif local > remote:
        print(f"[sync] this machine (step {local}) is ahead of the hub (step {remote}); keeping the local checkpoint")
    else:
        print(f"[sync] already at step {local}")
    remote_size = hub.size(f"{name}/train.log")
    local_log = os.path.join(run_dir, "train.log")
    local_size = os.path.getsize(local_log) if os.path.isfile(local_log) else 0
    if remote_size is not None and remote_size > local_size:
        hub.download_file(f"{name}/train.log", local_log)
        print(f"[sync] log restored ({remote_size} bytes)")
    return EXIT_OK


def watch(run_dir: str, hub, interval: float, stop_file: Optional[str] = None) -> int:
    """Push whenever the local checkpoint moves on; after the stop file appears, push once more and return."""
    pushed: Optional[int] = None
    while True:
        stopping = bool(stop_file) and os.path.exists(stop_file)
        step = read_local_step(run_dir)
        if stopping or (step is not None and step != pushed):
            try:
                if push(run_dir, hub) == EXIT_OK:
                    pushed = step
            except Exception as e:                       # a network hiccup must not end the watcher
                print(f"[sync] push failed ({type(e).__name__}: {e}); will try again")
        if stopping:
            return EXIT_OK
        time.sleep(interval)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Sync a training run through a private Hugging Face repo.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("push", "pull", "watch"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir", required=True, help="the run folder, e.g. <CKPT_ROOT>/grpo_poc15")
        sp.add_argument("--repo", required=True, help="<hf user>/<repo name>; created as a private repo if it does not exist")
        if name == "watch":
            sp.add_argument("--interval", type=float, default=180.0, help="seconds between checks")
            sp.add_argument("--stop-file", default=None, help="when this file appears, push once more and exit")
    args = p.parse_args(argv)

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[sync] HF_TOKEN is not set. Create a token with write access at huggingface.co/settings/tokens "
              "and put it in the environment (never in the code).")
        return EXIT_NO_TOKEN
    hub = make_hub(args.repo, token)
    if args.cmd == "push":
        return push(args.run_dir, hub)
    if args.cmd == "pull":
        return pull(args.run_dir, hub)
    return watch(args.run_dir, hub, args.interval, args.stop_file)


if __name__ == "__main__":
    sys.exit(main())
