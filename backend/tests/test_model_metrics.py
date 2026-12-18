from types import SimpleNamespace

import httpx

from src.api.routes import observability
from src.services import model_metrics
from src.services.vllm_metrics import parse_metrics_text, VLLMInstanceSnapshot


def test_gpu_memory_by_worker_and_systemd_unit(monkeypatch):
    def cgroup(path):
        if str(path) == "/proc/3/cgroup":
            return "0::/system.slice/nous-engine-basalt@test.service\n"
        raise FileNotFoundError

    monkeypatch.setattr(model_metrics.Path, "read_text", cgroup)
    processes = {
        0: [{"model_name": "a", "used_gpu_memory_mb": 7},
            {"pid": 3, "used_gpu_memory_mb": 30}],
        1: [{"model_name": "a", "used_gpu_memory_mb": 11},
            {"pid": 4, "used_gpu_memory_mb": 900}],
    }
    assert model_metrics.gpu_usage(processes, {"nous-engine-basalt@test.service": "b"}) == {
        "a": 18, "b": 30,
    }


async def test_runtime_metrics_without_touching_idle_timer(monkeypatch, tmp_path):
    config = tmp_path / "moss.yaml"
    config.write_text("stages: [{name: asr, factory_args: {max_running_requests: 8}}]")
    adapters = {
        "video": SimpleNamespace(runtime_id="wemm-video", _port=123, max_num_seqs=1, max_model_len=65536),
        "asr": SimpleNamespace(runtime_id="sglang-omni", base_url="http://localhost:456", _config_path=config),
        "qwen": SimpleNamespace(runtime_id="basalt", base_url="http://127.0.0.1:789",
                                _instance="test", max_model_len=131072),
        "shot": SimpleNamespace(runtime_id="shot-boundary"),
    }

    def get_adapter(key, *, touch):
        assert not touch
        return adapters[key]

    async def get(client, url):
        if url.endswith("/model_info"):
            return httpx.Response(200, request=httpx.Request("GET", url), json={
                "results": [{"stage": "asr", "data": {"running_batch_size": 1, "waiting_queue_size": 2}}],
            })
        assert url == "http://127.0.0.1:789/metrics?format=prometheus"
        return httpx.Response(200, request=httpx.Request("GET", url), text=(
            'basalt_requests_running{model_name="q"} 2\n'
            'basalt_requests_running_peak{model_name="q"} 4\n'
            'basalt_request_slots{model_name="q"} 4\n'
            'basalt_kv_cache_used_tokens{model_name="q"} 131072\n'
            'basalt_kv_cache_capacity_tokens{model_name="q"} 524288\n'
        ))

    async def fetch(name, port, timeout):
        config, stats = parse_metrics_text(
            'vllm:cache_config_info{kv_cache_size_tokens="138922"} 1.0\n'
            'vllm:kv_cache_usage_perc{engine="0"} 0.0\n'
        )
        return VLLMInstanceSnapshot(name, port, True, config, stats)

    monkeypatch.setattr(model_metrics, "fetch_instance", fetch)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(observability, "_gpu_processes", lambda _: {})
    manager = SimpleNamespace(loaded_model_ids=list(adapters), get_adapter=get_adapter, get_pid_map=dict)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(model_manager=manager)))
    rows = await observability.model_metrics(request)
    assert rows["qwen"] == dict(context=131072, limit=4, running=2, kv_tokens=524288,
                                kv_fraction=0.25, vram_mib=None)
    assert rows["video"] == dict(context=65536, limit=1, kv_tokens=138922, kv_fraction=0, vram_mib=None)
    assert rows["shot"] == dict(limit=1, kv_applicable=False, vram_mib=None)
    assert rows["asr"] == dict(limit=8, running=1, waiting=2, vram_mib=None)


async def test_unreachable_model_does_not_report_zero():
    def fail(request):
        raise httpx.ConnectError("offline")

    adapter = SimpleNamespace(runtime_id="basalt", base_url="http://127.0.0.1:789", max_model_len=131072)
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        assert await model_metrics.read_model("qwen", adapter, client) == {"context": 131072}
