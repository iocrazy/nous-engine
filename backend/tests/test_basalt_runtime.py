import fcntl
import hashlib
import io
import json
import runpy
import tarfile
from pathlib import Path

import httpx
import pytest

from src.services.inference import runtime_install
from src.services.inference.base import Message, TextRequest
from src.services.inference.llm_basalt import ManagedBasaltAdapter


@pytest.mark.asyncio
async def test_basalt_lifecycle_uses_registered_alias_and_running_version(monkeypatch):
    calls = []

    async def respond(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={
                "service": "basalt", "loaded": True, "model": "registered", "max_context": 8192,
            })
        if request.url.path == "/v1/status":
            return httpx.Response(200, json={"engine": "0.7.3"})
        assert request.url.path == "/v1/chat/completions"
        assert b'"model":"registered"' in request.content
        return httpx.Response(200, json={"choices": [{"message": {"content": "ready"}}]})

    adapter = ManagedBasaltAdapter(
        {}, basalt_url="http://127.0.0.1:18081", basalt_instance="qwen4-35b-a3b",
        basalt_model="registered", basalt_gpu=0, _transport=httpx.MockTransport(respond),
    )
    monkeypatch.setattr(adapter, "_control", calls.append)

    await adapter.load("cuda:0")
    assert adapter.runtime_version == "0.7.3"
    assert adapter.max_model_len == 8192
    result = await adapter.infer(TextRequest(
        request_id="test", model="public-name", messages=[Message(role="user", content="hello")],
    ))
    assert result.metadata["raw"]["choices"][0]["message"]["content"] == "ready"
    adapter.unload()
    assert not adapter.is_loaded
    assert calls == ["start", "stop"]


def _release(version):
    name = f"basalt-{version}-linux-x64"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        content = b"fake executable"
        member = tarfile.TarInfo(f"{name}/bin/basalt")
        member.mode = 0o755
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    payload = buffer.getvalue()
    return runtime_install.Release(version, f"{name}.tar.gz", len(payload), hashlib.sha256(payload).hexdigest()), payload


@pytest.mark.parametrize("version", [None, "v0.7.4"])
def test_basalt_release_handles_github_api_rate_limit(version, monkeypatch):
    release, _ = _release("v0.7.4")
    monkeypatch.setattr(runtime_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(runtime_install.platform, "system", lambda: "Linux")

    def respond(request):
        path = request.url.path
        if request.url.host == "api.github.com":
            return httpx.Response(403, headers={"x-ratelimit-remaining": "0"})
        if path.endswith("/latest"):
            return httpx.Response(302, headers={"location": "/jesdga95/basalt/releases/tag/v0.7.4"})
        if path.endswith("/expanded_assets/v0.7.4"):
            return httpx.Response(200, text=(
                '<clipboard-copy aria-label="Copy to clipboard digest for other.tar.gz" '
                f'value="sha256:{"f" * 64}"></clipboard-copy>'
                f'<clipboard-copy value="sha256:{release.digest}" '
                f'aria-label="Copy to clipboard digest for {release.asset}"></clipboard-copy>'
            ))
        assert request.method == "HEAD"
        assert path.endswith(f"/download/v0.7.4/{release.asset}")
        return httpx.Response(200, headers={"content-length": str(release.size)})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(runtime_install.httpx, "get", client.get)
        monkeypatch.setattr(runtime_install.httpx, "head", client.head)
        assert runtime_install.BasaltInstaller().release(version) == release


def test_runtime_upgrade_locks_running_instances_and_preserves_previous_version(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_install.BasaltInstaller, "root", tmp_path)
    installer = runtime_install.INSTALLERS["basalt"]
    first, first_archive = _release("v0.7.3")
    second, second_archive = _release("v0.7.4")
    archives = {first.version: first_archive, second.version: second_archive}
    monkeypatch.setattr(runtime_install.httpx, "stream", _http_stream(archives, first, second))

    failed_versions = {second.version}

    def run(cwd, env, *args):
        if args[-1] == "--version":
            return cwd.name
        if cwd.name in failed_versions:
            raise RuntimeError("dependency installation failed")
        (cwd / ".venv/lib/python3.13/site-packages/nvidia/cu13/lib").mkdir(parents=True, exist_ok=True)
        return ""

    monkeypatch.setattr(runtime_install.BasaltInstaller, "_run", staticmethod(run))
    installer.install(first)
    assert installer.installed() == first.version

    with (tmp_path / ".runtime.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        with pytest.raises(RuntimeError, match="先卸载"):
            installer.install(second)
    with pytest.raises(RuntimeError, match="dependency installation failed"):
        installer.install(second)
    assert installer.installed() == first.version

    failed_versions.clear()
    installer.install(second)
    assert installer.installed() == second.version


def _http_stream(archives, *releases):
    urls = {release.asset: archives[release.version] for release in releases}

    def stream(method, url, **kwargs):
        client = httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=urls[Path(request.url.path).name]),
        ))
        return client.stream(method, url)

    return stream


def test_prepared_runtime_selects_only_completed_versions(tmp_path, monkeypatch):
    installer = runtime_install.PreparedRuntimeInstaller("comfyui", "ComfyUI", "main.py")
    monkeypatch.setattr(runtime_install.PreparedRuntimeInstaller, "root", tmp_path)
    for version in ("v0.45.5", "v0.45.6"):
        root = tmp_path / version
        python = root / installer.executable
        python.parent.mkdir(parents=True)
        python.touch()
        (root / "main.py").touch()
    (tmp_path / "v0.45.5" / ".nous-prepared").touch()

    release = installer.release()
    assert release.version == "v0.45.5"
    installer.install(release)
    assert installer.selected_directory() == tmp_path / "v0.45.5"

    with pytest.raises(ValueError, match="尚未准备"):
        installer.release("v0.45.6")
    with pytest.raises(RuntimeError, match="尚未准备"):
        installer.install(runtime_install.RuntimeRelease("v0.45.6"))
    assert (tmp_path / "v0.45.6" / "main.py").is_file()

    (tmp_path / "v0.45.6" / ".nous-prepared").touch()
    with (tmp_path / ".runtime.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        with pytest.raises(RuntimeError, match="请先卸载"):
            installer.install(installer.release())
    assert installer.installed() == "v0.45.5"
    installer.install(installer.release())
    assert installer.installed() == "v0.45.6"


def test_basalt_control_parameters(monkeypatch):
    commands = []
    monkeypatch.setattr("subprocess.run", lambda args, **kw: commands.append(args))
    adapter = ManagedBasaltAdapter(
        {}, basalt_url="http://127.0.0.1:18081", basalt_instance="test",
        basalt_model="registered", basalt_gpu=0, max_model_len=131072, vram_reserve_mib=20480,
    )
    adapter._control("start")
    adapter._control("stop")
    assert commands[0][3:] == ["start", "test", "131072", "20480"]
    assert commands[1][3:] == ["stop", "test"]


def test_basalt_config_only_updates_launch_params(tmp_path):
    configure = runpy.run_path(str(Path(__file__).resolve().parents[2] / "infra/systemd/basalt-control"))["configure"]
    path = tmp_path / "instance.json"
    config = {"models": [{"model": "fixed", "gpu": 0}], "server": {"port": 18081}}
    path.write_text(json.dumps(config))
    configure(path, 131072, 24576)
    config["models"][0].update({"max-context": 131072, "vram-reserve-mib": 24576})
    assert json.loads(path.read_text()) == config
    for args in [(0, 128), (1048577, 128), (8192, 127), (8192, 1048577)]:
        with pytest.raises(SystemExit):
            configure(path, *args)
    assert json.loads(path.read_text()) == config
