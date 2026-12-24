import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from meetscribe.errors import MeetscribeError
from meetscribe.mcp_server import Job, TranscriptionJobs, create_server

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")


def test_stdio_protocol_and_error(tmp_path):
    async def exercise():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "meetscribe", "mcp", "--output-dir", str(tmp_path / "jobs")],
            env=dict(os.environ),  # The client filters it, and with it the audio safeguards.
        )
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            listed = await client.list_tools()
            assert {tool.name for tool in listed.tools} == {
                "start_transcription",
                "transcription_status",
                "read_transcript",
                "save_agent_revision",
                "cancel_transcription",
            }
            result = await client.call_tool(
                "start_transcription", {"source": str(tmp_path / "missing.wav")}
            )
            assert result.isError
            result = await client.call_tool("read_transcript", {"job_id": "../../etc/passwd"})
            assert result.isError

    asyncio.run(exercise())


def test_worker_failure_and_cleanup(tmp_path):
    from test_pipeline import _write_silence

    source = tmp_path / "audio.wav"
    _write_silence(source)
    config = tmp_path / "bad.toml"
    config.write_text('[asr]\nbackend = "nonexistent-test-backend"\n')
    jobs = TranscriptionJobs(tmp_path / "jobs", config)
    try:
        job_id = jobs.start(str(source))["job_id"]
        jobs.jobs[job_id].process.wait(timeout=20)
        status = jobs.status(job_id)
        assert status["status"] == "failed"
        assert "nonexistent-test-backend" in status["error"]
        with pytest.raises(MeetscribeError, match="not completed"):
            jobs.source(job_id)
        with pytest.raises(MeetscribeError, match="Unknown"):
            jobs.status("../")
    finally:
        jobs.close()


def test_tools_read_pages_and_save_revision(tmp_path):
    # Use a completed fake ASR job, but exercise actual MCP tool dispatch/validation.
    from unittest.mock import patch

    from meetscribe.config import AppConfig
    from meetscribe.pipeline import run_meeting
    from test_pipeline import FakeAsr, _write_silence

    source = tmp_path / "audio.wav"
    _write_silence(source)
    config = AppConfig()
    config.llm.polish_mode = "agent"
    run_meeting(config, mic=source, system=source, output=tmp_path / "transcript.md", asr=FakeAsr())
    worker = subprocess.Popen([sys.executable, "-c", "pass"])
    worker.wait(timeout=10)
    jobs = TranscriptionJobs(tmp_path)
    jobs.jobs["test"] = Job(worker, tmp_path)
    with patch("meetscribe.mcp_server.TranscriptionJobs", return_value=jobs):
        server = create_server(tmp_path)

    async def exercise():
        _, payload = await server.call_tool("read_transcript", {"job_id": "test", "limit": 1})
        assert payload["total"] == 2
        assert payload["next_offset"] == 1
        _, second = await server.call_tool("read_transcript", {"job_id": "test", "offset": 1})
        assert second["utterances"][0]["id"] == "u000001"
        assert second["source_revision"] == payload["source_revision"]
        assert second["next_offset"] is None
        _, saved = await server.call_tool(
            "save_agent_revision",
            {
                "job_id": "test",
                "source_revision": payload["source_revision"],
                "edits": {"u000000": "我們改 API。"},
                "summary": {"overview": "討論 API。", "decisions": ["修改 API"]},
            },
        )
        assert Path(saved["markdown_path"]).is_file()
        assert "討論 API。" in Path(saved["markdown_path"]).read_text()
        with pytest.raises(Exception, match="offset"):
            await server.call_tool("read_transcript", {"job_id": "test", "offset": -1})

    asyncio.run(exercise())


STUBBORN = """
import signal, subprocess, sys, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
time.sleep(60)
"""
# Exits at once and leaves a child in its process group.
CRASHED = """
import subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
"""


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        # A killed orphan may wait a moment for init to reap it.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return sys.platform != "linux"


def _wait_until(condition, timeout=20):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def _fake_worker(directory, code):
    """A job led by code, which prints the PID of the child it starts."""
    process = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, start_new_session=True
    )
    with process.stdout:
        child = int(process.stdout.readline())
    (directory / "worker.log").write_text("")
    return Job(process, directory), child


@pytest.fixture
def fake_ffmpeg(tmp_path, monkeypatch):
    """Put an ffmpeg on PATH that hangs, and return a function giving the PIDs it wrote."""
    tools = tmp_path / "tools"
    tools.mkdir()
    pids = tmp_path / "pids"
    program = tools / "ffmpeg"
    program.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, time\n"
        "child = os.fork()\n"
        "if child:\n"
        f"    path = pathlib.Path({str(pids)!r})\n"
        "    path.with_suffix('.tmp').write_text(f'{os.getppid()} {os.getpid()} {child}')\n"
        "    path.with_suffix('.tmp').rename(path)\n"
        "time.sleep(60)\n"
    )
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")

    def started():
        _wait_until(pids.exists)
        return [int(pid) for pid in pids.read_text().split()]

    yield started
    if pids.exists():
        for pid in pids.read_text().split():
            if _alive(int(pid)):
                os.kill(int(pid), signal.SIGKILL)


def _two_tracks(tmp_path):
    """A WAV, which is normalized first, and a file that needs ffmpeg."""
    from test_pipeline import _write_silence

    mic, system = tmp_path / "mic.wav", tmp_path / "system.m4a"
    _write_silence(mic)
    system.write_bytes(b"not audio")
    return mic, system


@posix_only
def test_cancel_stops_children_and_lets_the_worker_clean_up(tmp_path, fake_ffmpeg):
    mic, system = _two_tracks(tmp_path)
    jobs = TranscriptionJobs(tmp_path / "jobs")
    try:
        job_id = jobs.start(str(mic), str(system))["job_id"]
        pids = fake_ffmpeg()
        assert pids[0] == jobs.jobs[job_id].process.pid
        assert list(tmp_path.glob("jobs/*/*/.normalized-*/mic.wav"))
        with pytest.raises(MeetscribeError, match="already running"):
            jobs.start(str(mic))
        assert jobs.cancel(job_id)["status"] == "failed"
        assert not any(_alive(pid) for pid in pids)
        assert not list(tmp_path.glob("jobs/*/*/.normalized-*"))
        assert jobs.cancel(job_id)["status"] == "failed"
        assert jobs.start(str(mic))["status"] == "running"
    finally:
        jobs.close()


@posix_only
@pytest.mark.parametrize("ending", ["SIGTERM", "SIGKILL", "stdin"])
def test_server_shutdown_stops_the_worker_tree(tmp_path, fake_ffmpeg, ending):
    mic, system = _two_tracks(tmp_path)
    server = subprocess.Popen(
        [sys.executable, "-m", "meetscribe", "mcp", "--output-dir", str(tmp_path / "jobs")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    with server:
        try:
            for message in (
                {
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"},
                    },
                },
                {"method": "notifications/initialized"},
                {
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "start_transcription",
                        "arguments": {"source": str(mic), "system": str(system)},
                    },
                },
            ):
                server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")
                server.stdin.flush()
            pids = fake_ffmpeg()
            assert list(tmp_path.glob("jobs/*/*/.normalized-*/mic.wav"))
            if ending == "stdin":
                server.stdin.close()
            else:
                server.send_signal(getattr(signal, ending))
            server.wait(timeout=20)
            _wait_until(lambda: not any(_alive(pid) for pid in pids))
            assert not list(tmp_path.glob("jobs/*/*/.normalized-*"))
        finally:
            server.kill()


@posix_only
def test_stubborn_worker_is_killed_without_blocking_the_server(tmp_path, monkeypatch):
    from unittest.mock import patch

    monkeypatch.setattr("meetscribe.mcp_server.STOP_TIMEOUT", 1.0)
    jobs = TranscriptionJobs(tmp_path)
    jobs.jobs["busy"], child = _fake_worker(tmp_path, STUBBORN)
    with patch("meetscribe.mcp_server.TranscriptionJobs", return_value=jobs):
        server = create_server(tmp_path)

    async def exercise():
        cancel = asyncio.create_task(server.call_tool("cancel_transcription", {"job_id": "busy"}))
        await asyncio.sleep(0.2)
        started = time.monotonic()
        _, status = await server.call_tool("transcription_status", {"job_id": "busy"})
        assert time.monotonic() - started < 0.5
        assert status["status"] == "running" and not cancel.done()
        with pytest.raises(Exception, match="still stopping"):
            await server.call_tool("start_transcription", {"source": "unused.wav"})
        _, status = await cancel
        assert status["exit_code"] == -signal.SIGKILL

    try:
        asyncio.run(exercise())
        _wait_until(lambda: not _alive(child))
    finally:
        jobs.close()


@posix_only
def test_children_of_a_crashed_worker_are_stopped(tmp_path):
    jobs = TranscriptionJobs(tmp_path)
    jobs.jobs["crashed"], child = _fake_worker(tmp_path, CRASHED)
    try:
        _wait_until(lambda: jobs.status("crashed")["status"] != "running")
        assert not _alive(child)
    finally:
        jobs.close()


@posix_only
def test_exited_worker_group_is_never_signalled(tmp_path, monkeypatch):
    worker = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    worker.wait(timeout=20)
    sent = []
    # As if another process group now had the worker's old ID.
    monkeypatch.setattr("meetscribe.mcp_server.os.killpg", lambda pid, signum: sent.append(signum))
    monkeypatch.setattr("meetscribe.mcp_server.STOP_TIMEOUT", 0.1)
    monkeypatch.setattr("meetscribe.mcp_server.KILL_TIMEOUT", 0.1)
    Job(worker, tmp_path).stop()
    assert set(sent) == {0}


@pytest.mark.skipif(sys.platform != "linux", reason="needs a subreaper and /proc")
def test_unreaped_zombies_do_not_block_later_jobs(tmp_path):
    # The script adopts orphans, as PID 1 does in a container, and does not reap them.
    script = f"""
import ctypes, sys, time
from pathlib import Path
from test_mcp_server import CRASHED, _alive, _fake_worker, _wait_until
assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
job, child = _fake_worker(Path({str(tmp_path)!r}), CRASHED)
_wait_until(lambda: job.poll() is not None, timeout=10)
assert Path(f"/proc/{{child}}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_live_member_or_unknown_group_is_not_only_zombies(monkeypatch):
    from meetscribe import mcp_server

    assert not mcp_server._only_zombies(os.getpgrp())
    # As when /proc is missing: nothing is known, so the group still counts as alive.
    monkeypatch.setattr(mcp_server, "Path", lambda path: Path("/nonexistent"))
    assert not mcp_server._only_zombies(os.getpgrp())


@posix_only
def test_reaped_by_the_system_is_a_failure_without_signals(tmp_path, monkeypatch):
    previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    killpg, sent = os.killpg, []

    def recorded(pid, signum):
        sent.append(signum)
        killpg(pid, signum)

    monkeypatch.setattr("meetscribe.mcp_server.os.killpg", recorded)
    try:
        worker = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        (tmp_path / "worker.log").write_text("")
        jobs = TranscriptionJobs(tmp_path)
        jobs.jobs["lost"] = Job(worker, tmp_path)
        _wait_until(lambda: jobs.status("lost")["status"] != "running")
        assert jobs.status("lost")["status"] == "failed"
        # Even a kill that is asked for must not use an ID that is no longer reserved.
        jobs.jobs["lost"]._kill()
        assert set(sent) <= {0}
    finally:
        signal.signal(signal.SIGCHLD, previous)


@posix_only
def test_serve_restores_sigchld(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from meetscribe.mcp_server import serve

    seen = []
    server = SimpleNamespace(run=lambda **kwargs: seen.append(signal.getsignal(signal.SIGCHLD)))
    monkeypatch.setattr("meetscribe.mcp_server.create_server", lambda *args: server)
    previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        serve(tmp_path)
    finally:
        signal.signal(signal.SIGCHLD, previous)
    assert seen == [signal.SIG_DFL]


@pytest.mark.parametrize("failing", [None, "assign", "resume"])
def test_windows_worker_runs_only_inside_its_job(tmp_path, monkeypatch, failing):
    """The Windows branch with stand-ins, to check the order of the calls."""
    import ctypes
    from types import SimpleNamespace

    from meetscribe import mcp_server

    calls = []

    def popen(command, **kwargs):
        calls.append(("create", kwargs["creationflags"]))
        return SimpleNamespace(_handle=7, returncode=None, kill=lambda: calls.append("kill"))

    def assign(job, handle):
        calls.append(("assign", handle))
        if failing == "assign":
            raise OSError("refused")

    def resume(handle):
        calls.append(("resume", handle.value))
        return -1 if failing == "resume" else 0

    win32job = SimpleNamespace(
        CreateJobObject=lambda *args: "job",
        QueryInformationJobObject=lambda *args: {"BasicLimitInformation": {"LimitFlags": 0}},
        SetInformationJobObject=lambda *args: None,
        AssignProcessToJobObject=assign,
        JobObjectExtendedLimitInformation=9,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE=0x2000,
    )
    fake_subprocess = SimpleNamespace(
        Popen=popen, PIPE=-1, STDOUT=-2, CREATE_NEW_PROCESS_GROUP=0x200
    )
    ntdll = SimpleNamespace(NtResumeProcess=resume)
    monkeypatch.setitem(sys.modules, "win32job", win32job)
    monkeypatch.setattr(ctypes, "WinDLL", lambda name: ntdll, raising=False)
    monkeypatch.setattr(mcp_server, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(mcp_server, "subprocess", fake_subprocess)
    started = [("create", 0x204), ("assign", 7), ("resume", 7)]
    if failing is None:
        assert mcp_server._spawn(["worker"], None, tmp_path).windows_job == "job"
        assert calls == started
    else:
        with pytest.raises((OSError, MeetscribeError)):
            mcp_server._spawn(["worker"], None, tmp_path)
        assert calls == [*started[: 2 if failing == "assign" else 3], "kill"]


@pytest.mark.parametrize("python_path", [None, "", ".", "absolute"])
def test_worker_ignores_modules_in_the_current_directory(tmp_path, monkeypatch, python_path):
    planted = tmp_path / "cwd"
    (planted / "meetscribe").mkdir(parents=True)
    code = f"open({str(tmp_path / 'planted')!r}, 'w').close()\n"
    for name in ("meetscribe/__init__.py", "meetscribe/mcp_server.py", "typer.py", "wave.py"):
        (planted / name).write_text(code)
    monkeypatch.chdir(planted)
    if python_path is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        entry = str(planted) if python_path == "absolute" else python_path
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([entry, str(tmp_path / "other")]))
    config = tmp_path / "bad.toml"
    config.write_text('[asr]\nbackend = "nonexistent-test-backend"\n')
    from test_pipeline import _write_silence

    source = tmp_path / "audio.wav"
    _write_silence(source)
    jobs = TranscriptionJobs(tmp_path / "jobs", config)
    try:
        job_id = jobs.start(str(source))["job_id"]
        _wait_until(lambda: jobs.status(job_id)["status"] != "running")
        assert "nonexistent-test-backend" in jobs.status(job_id)["error"]
        assert not (tmp_path / "planted").exists()
    finally:
        jobs.close()


@posix_only
def test_job_files_are_private_and_an_existing_root_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr("meetscribe.mcp_server._spawn", lambda *args: None)
    mic, _ = _two_tracks(tmp_path)
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    previous = os.umask(0o022)
    try:
        for root in (shared, tmp_path / "new" / "jobs"):
            TranscriptionJobs(root).start(str(mic))
    finally:
        os.umask(previous)
    modes = {path: path.stat().st_mode & 0o777 for path in tmp_path.rglob("*")}
    assert modes[shared] == 0o755
    assert modes[tmp_path / "new"] == modes[tmp_path / "new" / "jobs"] == 0o700
    logs = [path for path in modes if path.name == "worker.log"]
    assert len(logs) == 2
    assert all(modes[log] == 0o600 and modes[log.parent] == 0o700 for log in logs)


@posix_only
def test_completed_job_reports_warnings(tmp_path):
    process = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    warning = {"status": "warning", "message": "system.wav holds no audio."}
    lines = ["not JSON", "[]", json.dumps({"status": "done", "message": "x"}), json.dumps(warning)]
    lines.append(lines[-1])  # Such as one about the model, which comes with each track.
    (tmp_path / "worker.log").write_text("\n".join(lines), encoding="utf-8")
    jobs = TranscriptionJobs(tmp_path)
    jobs.jobs["done"] = Job(process, tmp_path)
    _wait_until(lambda: jobs.status("done")["status"] != "running")
    assert jobs.status("done")["warnings"] == ["system.wav holds no audio."]
    (tmp_path / "worker.log").write_text(lines[2], encoding="utf-8")
    assert "warnings" not in jobs.status("done")
    assert "model" not in jobs.status("done")
    used = {"event": "log", "stage": "asr", "data": {"used_model": "turbo"}}
    other = {"event": "log", "stage": "asr", "data": {"model": "/home/me/turbo"}}
    text = "\n".join([*lines, json.dumps(other), json.dumps(used), json.dumps(other)])
    (tmp_path / "worker.log").write_text(text, encoding="utf-8")
    assert jobs.status("done")["model"] == "turbo"
    (tmp_path / "worker.log").write_text("[" * 200_000 + "\n" + text, encoding="utf-8")
    assert jobs.status("done")["model"] == "turbo"
    assert jobs.source("done") == tmp_path / "transcript.json"
    values = {"mic: a.bin; system: acme/b@v2": True, "mic: unknown; system: b": True}
    refused = ("", chr(0xD800), "turbo" + chr(0xD800), " /home/alice/m.bin", "/home/alice/m.bin")
    values |= dict.fromkeys((*refused, "home/alice/m.bin", "file:/home/alice/m.bin"), False)
    values |= {"u:pw@h.example/v1": False, "mic: /home/alice/m.bin; system: b": False}
    for value, shown in values.items():  # The last one counts, also when it is not shown.
        last = json.dumps(used | {"data": {"used_model": value}})
        (tmp_path / "worker.log").write_text(text + "\n" + last, encoding="utf-8")
        assert jobs.status("done").get("model") == (value if shown else None)
