"""
training/test_ckpt_sync.py
===========================
Checks on ckpt_sync.py, which moves a training run between machines through a private
Hugging Face repo. Nothing here touches the network: the hub is replaced by a folder on disk
that behaves like one, including being cut off half way through an upload.

The tests are about not losing training: the tracker goes up last, a newer checkpoint is never
replaced by an older one, a mistyped repo name stops the run, and a log is never overwritten
by a shorter one.

Run with (from the repo root):
    python training/test_ckpt_sync.py
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import shutil
import sys
import tempfile
import threading
import time

_repo_root = os.getcwd()
sys.path.insert(0, _repo_root)

from training import ckpt_sync as cs


class FakeHub:
    """A hub that lives in a folder. Records every call so the order of operations can be checked."""

    def __init__(self, root, repo_exists=True):
        self.root = root
        self.repo_exists = repo_exists
        self.calls = []
        self.fail_upload_folder_after_files = None     # simulate a cut-off upload: copy this many files, then raise
        self.empty_downloads = False

    def _p(self, path):
        return os.path.join(self.root, path)

    def _need_repo(self):
        if not self.repo_exists:
            raise cs.RepoMissing("404")

    def ensure_repo(self):
        self.calls.append(("ensure_repo",))
        self.repo_exists = True

    def read_text(self, path):
        self._need_repo()
        p = self._p(path)
        return open(p, encoding="utf-8").read() if os.path.isfile(p) else None

    def size(self, path):
        self._need_repo()
        p = self._p(path)
        return os.path.getsize(p) if os.path.isfile(p) else None

    def upload_text(self, text, path):
        self.calls.append(("upload_text", path))
        os.makedirs(os.path.dirname(self._p(path)), exist_ok=True)
        with open(self._p(path), "w", encoding="utf-8") as f:
            f.write(text)

    def upload_file(self, local_path, path):
        self.calls.append(("upload_file", path))
        os.makedirs(os.path.dirname(self._p(path)), exist_ok=True)
        shutil.copyfile(local_path, self._p(path))

    def upload_folder(self, local_dir, path):
        self.calls.append(("upload_folder", path))
        copied = 0
        for base, _, files in os.walk(local_dir):
            for fn in sorted(files):
                if self.fail_upload_folder_after_files is not None and copied >= self.fail_upload_folder_after_files:
                    raise ConnectionError("connection dropped")
                rel = os.path.relpath(os.path.join(base, fn), local_dir)
                dest = self._p(os.path.join(path, rel))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copyfile(os.path.join(base, fn), dest)
                copied += 1

    def list_subfolders(self, path):
        p = self._p(path)
        return sorted(d for d in os.listdir(p) if os.path.isdir(os.path.join(p, d))) if os.path.isdir(p) else []

    def delete_folder(self, path):
        self.calls.append(("delete_folder", path))
        shutil.rmtree(self._p(path), ignore_errors=True)

    def download_folder(self, path, dest_parent):
        self.calls.append(("download_folder", path))
        dest = os.path.join(dest_parent, os.path.basename(path))
        os.makedirs(dest, exist_ok=True)
        if self.empty_downloads:
            return
        shutil.copytree(self._p(path), dest, dirs_exist_ok=True)

    def download_file(self, path, local_path):
        self.calls.append(("download_file", path))
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        shutil.copyfile(self._p(path), local_path)

    def names(self):
        return [c[0] for c in self.calls]


def make_run(root, name="grpo_poc15", steps=(5, 6), tracker=6, log="step:1 - a:1\nstep:2 - a:2\n"):
    run_dir = os.path.join(root, name)
    ckpt = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt, exist_ok=True)
    for s in steps:
        d = os.path.join(ckpt, f"global_step_{s}", "actor")
        os.makedirs(os.path.join(d, "lora_adapter"), exist_ok=True)
        for fn, body in (("model.pt", f"model-{s}"), ("optim.pt", f"optim-{s}"), ("lora_adapter/adapter.bin", f"lora-{s}")):
            with open(os.path.join(d, fn), "w") as f:
                f.write(body * 50)
    if tracker is not None:
        with open(os.path.join(ckpt, cs.TRACKER), "w") as f:
            f.write(str(tracker))
    if log is not None:
        with open(os.path.join(run_dir, "train.log"), "w") as f:
            f.write(log)
    return run_dir


def tree_digest(path):
    h = hashlib.sha256()
    for base, dirs, files in os.walk(path):
        dirs.sort()
        for fn in sorted(files):
            full = os.path.join(base, fn)
            h.update(os.path.relpath(full, path).encode())
            h.update(open(full, "rb").read())
    return h.hexdigest()


class Sandbox:
    def __enter__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.hub = FakeHub(os.path.join(self.root, "hub"))
        os.makedirs(self.hub.root)
        return self

    def __exit__(self, *a):
        self._tmp.cleanup()

    def machine(self, name):
        d = os.path.join(self.root, name)
        os.makedirs(d, exist_ok=True)
        return d


# ------------------------------------------------------------------ push

def test_push_uploads_the_newest_checkpoint_and_puts_the_tracker_last():
    with Sandbox() as sb:
        run = make_run(sb.machine("colab"))
        assert cs.push(run, sb.hub) == cs.EXIT_OK
        names = sb.hub.names()
        first_upload = names.index("upload_folder")
        tracker_call = names.index("upload_text")
        assert first_upload < tracker_call, "the tracker must be uploaded after the checkpoint it names"
        assert sb.hub.read_text("grpo_poc15/checkpoints/" + cs.TRACKER) == "6"
        assert tree_digest(os.path.join(run, "checkpoints", "global_step_6")) == \
            tree_digest(os.path.join(sb.hub.root, "grpo_poc15", "checkpoints", "global_step_6"))
        assert sb.hub.list_subfolders("grpo_poc15/checkpoints") == ["global_step_6"], "step 5 is not newest and is not uploaded"
        assert open(os.path.join(sb.hub.root, "grpo_poc15", "train.log")).read() == "step:1 - a:1\nstep:2 - a:2\n"


def test_push_removes_older_remote_steps_only_after_the_tracker_moved():
    with Sandbox() as sb:
        run = make_run(sb.machine("a"), steps=(3,), tracker=3)
        cs.push(run, sb.hub)
        run2 = make_run(sb.machine("b"), steps=(4,), tracker=4)
        sb.hub.calls.clear()
        cs.push(run2, sb.hub)
        names = sb.hub.names()
        assert names.index("upload_text") < names.index("delete_folder")
        assert sb.hub.list_subfolders("grpo_poc15/checkpoints") == ["global_step_4"]
        assert sb.hub.read_text("grpo_poc15/checkpoints/" + cs.TRACKER) == "4"


def test_a_cut_off_upload_leaves_the_hub_pointing_at_the_old_checkpoint():
    with Sandbox() as sb:
        old = make_run(sb.machine("a"), steps=(3,), tracker=3)
        cs.push(old, sb.hub)
        new = make_run(sb.machine("b"), steps=(4,), tracker=4)
        sb.hub.fail_upload_folder_after_files = 1
        try:
            cs.push(new, sb.hub)
        except ConnectionError:
            pass
        else:
            raise AssertionError("the simulated failure did not propagate")
        assert sb.hub.read_text("grpo_poc15/checkpoints/" + cs.TRACKER) == "3", "the tracker moved before the upload finished"
        assert os.path.isdir(os.path.join(sb.hub.root, "grpo_poc15", "checkpoints", "global_step_3", "actor")), "the old checkpoint was lost"
        # and the hub still pulls cleanly to a new machine
        fresh = os.path.join(sb.machine("c"), "grpo_poc15")
        assert cs.pull(fresh, sb.hub) == cs.EXIT_OK
        assert cs.read_local_step(fresh) == 3


def test_push_never_replaces_a_newer_hub_checkpoint_with_an_older_one():
    with Sandbox() as sb:
        ahead = make_run(sb.machine("kaggle"), steps=(9,), tracker=9)
        cs.push(ahead, sb.hub)
        behind = make_run(sb.machine("colab"), steps=(6,), tracker=6)
        sb.hub.calls.clear()
        assert cs.push(behind, sb.hub) == cs.EXIT_REMOTE_AHEAD
        assert "upload_folder" not in sb.hub.names() and "upload_text" not in sb.hub.names() and "delete_folder" not in sb.hub.names()
        assert sb.hub.read_text("grpo_poc15/checkpoints/" + cs.TRACKER) == "9"


def test_pushing_the_same_step_again_uploads_no_checkpoint_but_still_syncs_the_log():
    with Sandbox() as sb:
        run = make_run(sb.machine("a"))
        cs.push(run, sb.hub)
        with open(os.path.join(run, "train.log"), "a") as f:
            f.write("step:3 - a:3\n")
        sb.hub.calls.clear()
        assert cs.push(run, sb.hub) == cs.EXIT_OK
        assert "upload_folder" not in sb.hub.names()
        assert "step:3" in open(os.path.join(sb.hub.root, "grpo_poc15", "train.log")).read()


def test_a_shorter_log_never_overwrites_a_longer_one_on_the_hub():
    with Sandbox() as sb:
        long_run = make_run(sb.machine("a"), log="line\n" * 500)
        cs.push(long_run, sb.hub)
        short_run = make_run(sb.machine("b"), steps=(6,), tracker=6, log="line\n" * 3)
        cs.push(short_run, sb.hub)
        assert os.path.getsize(os.path.join(sb.hub.root, "grpo_poc15", "train.log")) == len("line\n" * 500)
        extras = [f for f in os.listdir(os.path.join(sb.hub.root, "grpo_poc15")) if f.startswith("train.log.")]
        assert len(extras) == 1, f"the shorter log should be kept under another name, found {extras}"


def test_push_with_no_complete_checkpoint_changes_nothing():
    with Sandbox() as sb:
        run = make_run(sb.machine("a"), steps=(), tracker=7)           # tracker names a folder that is not there
        assert cs.push(run, sb.hub) == cs.EXIT_OK
        assert sb.hub.calls == []


# ------------------------------------------------------------------ pull

def test_pull_restores_a_run_on_a_fresh_machine_exactly():
    with Sandbox() as sb:
        run = make_run(sb.machine("colab"))
        cs.push(run, sb.hub)
        fresh = os.path.join(sb.machine("kaggle"), "grpo_poc15")
        assert cs.pull(fresh, sb.hub) == cs.EXIT_OK
        assert cs.read_local_step(fresh) == 6
        assert tree_digest(os.path.join(fresh, "checkpoints", "global_step_6")) == \
            tree_digest(os.path.join(run, "checkpoints", "global_step_6"))
        assert open(os.path.join(fresh, "train.log")).read() == open(os.path.join(run, "train.log")).read()
        assert not os.path.exists(os.path.join(fresh, ".sync_tmp")), "temporary download folder left behind"


def test_pull_keeps_a_newer_local_checkpoint():
    with Sandbox() as sb:
        cs.push(make_run(sb.machine("a"), steps=(4,), tracker=4), sb.hub)
        local = make_run(sb.machine("b"), steps=(8,), tracker=8)
        before = tree_digest(os.path.join(local, "checkpoints"))
        assert cs.pull(local, sb.hub) == cs.EXIT_OK
        assert tree_digest(os.path.join(local, "checkpoints")) == before
        assert "download_folder" not in sb.hub.names()


def test_pull_when_already_up_to_date_downloads_no_checkpoint():
    with Sandbox() as sb:
        run = make_run(sb.machine("a"))
        cs.push(run, sb.hub)
        sb.hub.calls.clear()
        assert cs.pull(run, sb.hub) == cs.EXIT_OK
        assert "download_folder" not in sb.hub.names()


def test_pull_from_a_missing_repo_fails_loudly_and_touches_nothing():
    with Sandbox() as sb:
        sb.hub.repo_exists = False
        run = os.path.join(sb.machine("kaggle"), "grpo_poc15")
        assert cs.pull(run, sb.hub) == cs.EXIT_REPO_MISSING
        assert not os.path.exists(run)


def test_pull_when_the_hub_has_no_checkpoint_for_this_run_is_a_clean_no_op():
    with Sandbox() as sb:
        run = os.path.join(sb.machine("kaggle"), "gigpo_poc15")
        assert cs.pull(run, sb.hub) == cs.EXIT_OK
        assert cs.read_local_step(run) is None


def test_an_empty_download_is_rejected_and_the_local_run_is_unchanged():
    with Sandbox() as sb:
        cs.push(make_run(sb.machine("a"), steps=(6,), tracker=6), sb.hub)
        local = make_run(sb.machine("b"), steps=(2,), tracker=2)
        sb.hub.empty_downloads = True
        assert cs.pull(local, sb.hub) == cs.EXIT_BAD_DOWNLOAD
        assert cs.read_local_step(local) == 2
        assert not os.path.exists(os.path.join(local, "checkpoints", "global_step_6"))


def test_pull_keeps_the_longer_log():
    with Sandbox() as sb:
        cs.push(make_run(sb.machine("a"), steps=(6,), tracker=6, log="x\n" * 10), sb.hub)
        local = make_run(sb.machine("b"), steps=(6,), tracker=6, log="y\n" * 400)
        cs.pull(local, sb.hub)
        assert open(os.path.join(local, "train.log")).read() == "y\n" * 400


# ------------------------------------------------------------------ watch and the command line

def wait_for(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_watch_pushes_each_new_step_once_and_pushes_again_when_told_to_stop():
    with Sandbox() as sb:
        run = make_run(sb.machine("kaggle"), steps=(1,), tracker=1)
        stop = os.path.join(sb.root, "stop")
        result = {}
        t = threading.Thread(target=lambda: result.update(rc=cs.watch(run, sb.hub, 0.02, stop)))
        t.start()
        assert wait_for(lambda: sb.hub.read_text("grpo_poc15/checkpoints/" + cs.TRACKER) == "1")
        time.sleep(0.2)
        assert sb.hub.names().count("upload_folder") == 1, "the same step was uploaded more than once"
        # a new step appears
        make_run(sb.machine("kaggle"), steps=(1, 2), tracker=2)
        assert wait_for(lambda: sb.hub.read_text("grpo_poc15/checkpoints/" + cs.TRACKER) == "2")
        # the last step lands just as training ends
        make_run(sb.machine("kaggle"), steps=(1, 2, 3), tracker=3)
        open(stop, "w").close()
        t.join(timeout=10)
        assert not t.is_alive() and result.get("rc") == cs.EXIT_OK
        assert sb.hub.read_text("grpo_poc15/checkpoints/" + cs.TRACKER) == "3", "the final step was not pushed on stop"


def test_watch_pushes_the_final_log_on_stop_even_when_no_new_step_appeared():
    with Sandbox() as sb:
        run = make_run(sb.machine("kaggle"), steps=(1,), tracker=1, log="a\n")
        stop = os.path.join(sb.root, "stop")
        t = threading.Thread(target=lambda: cs.watch(run, sb.hub, 0.02, stop))
        t.start()
        assert wait_for(lambda: sb.hub.read_text("grpo_poc15/checkpoints/" + cs.TRACKER) == "1")
        with open(os.path.join(run, "train.log"), "a") as f:
            f.write("the last lines of the run\n")
        open(stop, "w").close()
        t.join(timeout=10)
        assert not t.is_alive()
        assert "the last lines" in open(os.path.join(sb.hub.root, "grpo_poc15", "train.log")).read()


def test_watch_survives_a_failed_upload_and_retries():
    with Sandbox() as sb:
        run = make_run(sb.machine("kaggle"), steps=(1,), tracker=1)
        sb.hub.fail_upload_folder_after_files = 0
        stop = os.path.join(sb.root, "stop")
        t = threading.Thread(target=lambda: cs.watch(run, sb.hub, 0.02, stop))
        with contextlib.redirect_stdout(io.StringIO()):
            t.start()
            assert wait_for(lambda: sb.hub.names().count("upload_folder") >= 2), "no retry after the failure"
            sb.hub.fail_upload_folder_after_files = None
            assert wait_for(lambda: sb.hub.read_text("grpo_poc15/checkpoints/" + cs.TRACKER) == "1")
            open(stop, "w").close()
            t.join(timeout=10)
        assert not t.is_alive()


def test_the_command_line_needs_a_token_and_never_prints_it():
    secret = "hf_SECRET_TOKEN_VALUE"
    with Sandbox() as sb:
        run = make_run(sb.machine("a"))
        real_make_hub = cs.make_hub
        seen = {}
        cs.make_hub = lambda repo, token: (seen.update(repo=repo, token=token), sb.hub)[1]
        old = os.environ.pop("HF_TOKEN", None)
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                assert cs.main(["push", "--run-dir", run, "--repo", "me/runs"]) == cs.EXIT_NO_TOKEN
            assert seen == {}, "a hub client was created without a token"
            os.environ["HF_TOKEN"] = secret
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                assert cs.main(["push", "--run-dir", run, "--repo", "me/runs"]) == cs.EXIT_OK
                assert cs.main(["pull", "--run-dir", os.path.join(sb.machine("b"), "grpo_poc15"), "--repo", "me/runs"]) == cs.EXIT_OK
            assert seen == {"repo": "me/runs", "token": secret}
            assert secret not in out.getvalue()
        finally:
            cs.make_hub = real_make_hub
            os.environ.pop("HF_TOKEN", None)
            if old is not None:
                os.environ["HF_TOKEN"] = old


# ------------------------------------------------------------------ the real Hugging Face client

def _have_hf():
    try:
        import huggingface_hub  # noqa: F401
        return True
    except ImportError:
        return False


def test_the_real_client_only_uses_arguments_that_huggingface_hub_has():
    if not _have_hf():
        print("      (skipped: huggingface_hub is not installed)")
        return
    import inspect
    import huggingface_hub as h
    from huggingface_hub import HfApi

    wanted = {
        "create_repo": ["repo_id", "private", "exist_ok"],
        "upload_file": ["path_or_fileobj", "path_in_repo", "repo_id", "commit_message"],
        "upload_folder": ["folder_path", "path_in_repo", "repo_id", "commit_message"],
        "delete_folder": ["path_in_repo", "repo_id", "commit_message"],
        "list_repo_tree": ["repo_id", "path_in_repo", "recursive"],
        "get_paths_info": ["repo_id", "paths"],
    }
    for fn, args in wanted.items():
        params = inspect.signature(getattr(HfApi, fn)).parameters
        for a in args:
            assert a in params, f"HfApi.{fn} has no argument {a}"
    for fn, args in {"hf_hub_download": ["repo_id", "filename", "token", "force_download"],
                     "snapshot_download": ["repo_id", "allow_patterns", "local_dir", "token"]}.items():
        params = inspect.signature(getattr(h, fn)).parameters
        for a in args:
            assert a in params, f"{fn} has no argument {a}"
    try:
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError  # noqa: F401
    except ImportError:
        from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError  # noqa: F401
    from huggingface_hub.hf_api import RepoFolder
    assert RepoFolder.__name__ == "RepoFolder"      # list_subfolders recognises folders by this class name


def test_the_real_client_passes_the_right_things_to_the_hub_api():
    if not _have_hf():
        print("      (skipped: huggingface_hub is not installed)")
        return
    import huggingface_hub as h

    class RepoFolder:
        def __init__(self, path):
            self.path = path

    class RepoFile:
        def __init__(self, path):
            self.path = path

    log = []

    class FakeApi:
        def __init__(self, token=None):
            log.append(("token", token))

        def create_repo(self, repo_id, **kw):
            log.append(("create_repo", repo_id, kw))

        def list_repo_tree(self, repo_id, path_in_repo=None, recursive=False):
            return [RepoFolder("run/checkpoints/global_step_3"), RepoFile("run/checkpoints/latest_checkpointed_iteration.txt")]

        def delete_folder(self, path_in_repo, repo_id, commit_message=None):
            log.append(("delete_folder", path_in_repo, repo_id))

        def upload_text_probe(self):
            pass

    real = h.HfApi
    h.HfApi = FakeApi
    try:
        client = cs.HubClient("me/runs", "tok")
        client.ensure_repo()
        assert ("create_repo", "me/runs", {"private": True, "exist_ok": True}) in log, "the repo must be created private"
        assert client.list_subfolders("run/checkpoints") == ["global_step_3"], "files must not be listed as folders"
        client.delete_folder("run/checkpoints/global_step_3")
        assert ("delete_folder", "run/checkpoints/global_step_3", "me/runs") in log
        assert ("token", "tok") in log
    finally:
        h.HfApi = real


if __name__ == "__main__":
    tests = [
        test_push_uploads_the_newest_checkpoint_and_puts_the_tracker_last,
        test_push_removes_older_remote_steps_only_after_the_tracker_moved,
        test_a_cut_off_upload_leaves_the_hub_pointing_at_the_old_checkpoint,
        test_push_never_replaces_a_newer_hub_checkpoint_with_an_older_one,
        test_pushing_the_same_step_again_uploads_no_checkpoint_but_still_syncs_the_log,
        test_a_shorter_log_never_overwrites_a_longer_one_on_the_hub,
        test_push_with_no_complete_checkpoint_changes_nothing,
        test_pull_restores_a_run_on_a_fresh_machine_exactly,
        test_pull_keeps_a_newer_local_checkpoint,
        test_pull_when_already_up_to_date_downloads_no_checkpoint,
        test_pull_from_a_missing_repo_fails_loudly_and_touches_nothing,
        test_pull_when_the_hub_has_no_checkpoint_for_this_run_is_a_clean_no_op,
        test_an_empty_download_is_rejected_and_the_local_run_is_unchanged,
        test_pull_keeps_the_longer_log,
        test_watch_pushes_each_new_step_once_and_pushes_again_when_told_to_stop,
        test_watch_pushes_the_final_log_on_stop_even_when_no_new_step_appeared,
        test_watch_survives_a_failed_upload_and_retries,
        test_the_command_line_needs_a_token_and_never_prints_it,
        test_the_real_client_only_uses_arguments_that_huggingface_hub_has,
        test_the_real_client_passes_the_right_things_to_the_hub_api,
    ]

    passed = failed = 0
    for test_fn in tests:
        try:
            test_fn()
            print(f"  OK:  {test_fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAILED: {test_fn.__name__} -- {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {test_fn.__name__} -- {type(e).__name__}: {e}")
            failed += 1

    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 50)

    if failed > 0:
        sys.exit(1)
