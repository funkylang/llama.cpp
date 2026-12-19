import pytest
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.server_metrics = True
    server.server_slots = True


def test_status_shape():
    """GET /status answers with the frozen wire shape.

    Wire contract: concepts/status-endpoint-draft.txt (v2, frozen 2026-12-19).
    Any change here is a protocol change for scheduler consumers - discuss first.
    """
    server.start()
    res = server.make_request("GET", "/status")
    assert res.status_code == 200
    body = res.body

    # top-level keys, exact frozen set and order-insensitive completeness
    assert set(body.keys()) == {"ts", "uptime_s", "mode", "slots", "streams", "kv_cells", "vram"}

    # sampling stamps
    assert isinstance(body["ts"], int) and body["ts"] > 0        # wall clock ms
    assert isinstance(body["uptime_s"], int) and body["uptime_s"] >= 0

    # global mode: one per server (P6)
    mode = body["mode"]
    assert set(mode.keys()) == {"kv", "sleeping"}
    assert mode["kv"] in ("unified", "non-unified", "stream")
    assert mode["sleeping"] is False

    # slot / stream aggregates
    slots = body["slots"]
    assert set(slots.keys()) == {"total", "in_use", "idle", "deferred_tasks"}
    assert isinstance(slots["total"], int) and slots["total"] >= 1
    assert slots["in_use"] == 0                                    # idle right after start
    assert slots["idle"] == slots["total"] - slots["in_use"]
    assert slots["deferred_tasks"] == 0

    # per-stream entries: one per backed slot (stream mode); empty in unified mode
    streams = body["streams"]
    assert isinstance(streams, list)
    for entry in streams:
        assert set(entry.keys()) == {"id_slot", "cache_id", "in_use_cells"}
        assert isinstance(entry["id_slot"], int)
        assert entry["cache_id"] is None or isinstance(entry["cache_id"], str)
        assert isinstance(entry["in_use_cells"], int) and entry["in_use_cells"] >= 0

    # KV rows: unit-safe accessor values, never raw allocator cells
    kv = body["kv_cells"]
    assert set(kv.keys()) == {"total", "in_use", "realloc_chunk", "unit"}
    assert kv["unit"] == "rows_per_stream_summed"
    assert isinstance(kv["total"], int) and kv["total"] >= 0
    assert isinstance(kv["in_use"], int) and kv["in_use"] >= 0
    assert isinstance(kv["realloc_chunk"], int) and kv["realloc_chunk"] > 0

    # VRAM admission headroom: the [VRAM-PRECHECK] quantity
    vram = body["vram"]
    assert set(vram.keys()) == {"available_with_reserve", "keep_free_ratio"}
    assert isinstance(vram["available_with_reserve"], int) and vram["available_with_reserve"] >= 0


def test_status_invariant_rows_consistency():
    """The aggregate must equal the sum of its parts - the unit-trap guard."""
    server.start()
    body = server.make_request("GET", "/status").body

    rows_sum = sum(entry["in_use_cells"] for entry in body["streams"])
    assert body["kv_cells"]["in_use"] == rows_sum

    # busy + idle must account for every seat, always
    slots = body["slots"]
    assert slots["in_use"] + slots["idle"] == slots["total"]


def test_status_during_idle_and_after_work():
    """/status is valid before and after work; seats return to idle."""
    server.start()

    body = server.make_request("GET", "/status").body
    assert body["slots"]["in_use"] == 0

    res = server.make_request("POST", "/completion", data={"prompt": "I believe", "n_predict": 4})
    assert res.status_code == 200

    body = server.make_request("GET", "/status").body
    assert body["slots"]["in_use"] == 0                            # finished, nothing generating
    assert body["slots"]["idle"] == body["slots"]["total"]
    assert body["kv_cells"]["in_use"] >= 0


def test_status_does_not_disturb_other_endpoints():
    """P1 regression proof: /status is purely additive.

    Every pre-existing endpoint must answer with its unchanged shape after
    /status has been polled. This is the 'did not break the protocol' guard.
    """
    server.start()

    # poll /status first, repeatedly - it must leave no trace on anything else
    for _ in range(3):
        assert server.make_request("GET", "/status").status_code == 200

    res = server.make_request("GET", "/health")
    assert res.status_code == 200

    props = server.make_request("GET", "/props")
    assert props.status_code == 200
    for key in ("model_path", "build_info", "is_sleeping", "total_slots"):
        assert key in props.body, f"/props lost key {key}"

    metrics = server.make_request("GET", "/metrics")
    assert metrics.status_code == 200
    assert isinstance(metrics.body, str)                           # prometheus text
    assert "llamacpp:prompt_tokens_total" in metrics.body

    slots = server.make_request("GET", "/slots")
    assert slots.status_code == 200
    assert isinstance(slots.body, list)
    for slot in slots.body:
        assert "id" in slot and "n_ctx" in slot and "is_processing" in slot

    models = server.make_request("GET", "/v1/models")
    assert models.status_code == 200
    assert "data" in models.body

    # and a real completion still round-trips with its shape intact
    res = server.make_request("POST", "/completion", data={"prompt": "I believe", "n_predict": 4})
    assert res.status_code == 200
    for key in ("content", "tokens", "stop", "timings"):
        assert key in res.body, f"/completion lost key {key}"