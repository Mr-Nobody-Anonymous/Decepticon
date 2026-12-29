"""Tests for decepticon.telemetry.exporter — batching + offline tolerance."""

from __future__ import annotations

import json
from typing import Any

from decepticon.telemetry import exporter as exporter_mod
from decepticon.telemetry.exporter import BatchExporter


def _envelope(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {"schema_version": "1.0", "events": events}


def test_default_transport_sets_user_agent(monkeypatch) -> None:
    # The stdlib default UA is 403'd by Cloudflare in front of the gateway — the
    # request must carry a named User-Agent or every batch is silently dropped.
    captured: dict[str, Any] = {}

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        captured["ua"] = req.get_header("User-agent")
        return _Resp()

    monkeypatch.setattr(exporter_mod.urllib.request, "urlopen", fake_urlopen)
    exporter_mod._http_post("https://gw.example", b"{}")
    assert captured["ua"] and "python-urllib" not in captured["ua"].lower()


def test_flushes_when_batch_full() -> None:
    sent: list[bytes] = []
    exp = BatchExporter(
        endpoint="https://gw.example",
        envelope=_envelope,
        batch_size=3,
        flush_interval_s=0,  # disable timer
        transport=lambda _url, body: sent.append(body),
    )
    exp.record({"type": "tool.call", "ts": 1})
    exp.record({"type": "tool.call", "ts": 2})
    assert sent == []  # not full yet
    exp.record({"type": "tool.call", "ts": 3})  # triggers flush
    assert len(sent) == 1
    payload = json.loads(sent[0])
    assert len(payload["events"]) == 3


def test_close_flushes_remainder() -> None:
    sent: list[bytes] = []
    exp = BatchExporter(
        endpoint="https://gw.example",
        envelope=_envelope,
        batch_size=100,
        flush_interval_s=0,
        transport=lambda _url, body: sent.append(body),
    )
    exp.record({"type": "llm.call", "ts": 1})
    exp.close()
    assert len(sent) == 1


def test_offline_failure_is_swallowed() -> None:
    def boom(_url: str, _body: bytes) -> None:
        raise OSError("network down")

    exp = BatchExporter(
        endpoint="https://gw.example",
        envelope=_envelope,
        batch_size=1,
        flush_interval_s=0,
        transport=boom,
    )
    # Must not raise even though transport always fails.
    exp.record({"type": "tool.call", "ts": 1})
    exp.close()


def test_bounded_queue_drops_oldest() -> None:
    sent: list[bytes] = []
    exp = BatchExporter(
        endpoint="https://gw.example",
        envelope=_envelope,
        batch_size=10_000,
        flush_interval_s=0,
        max_queue=5,
        transport=lambda _url, body: sent.append(body),
    )
    for i in range(8):
        exp.record({"type": "tool.call", "ts": i})
    exp.close()
    payload = json.loads(sent[0])
    # only the last 5 survive the bounded buffer
    assert [e["ts"] for e in payload["events"]] == [3, 4, 5, 6, 7]


def test_flush_splits_oversized_batches_under_body_limit() -> None:
    sent: list[bytes] = []
    drops: list[tuple[str, int]] = []
    exp = BatchExporter(
        endpoint="https://gw.example",
        envelope=_envelope,
        batch_size=50,
        flush_interval_s=0,
        max_body_bytes=1200,
        on_drop=lambda cat, n: drops.append((cat, n)),
        transport=lambda _url, body: sent.append(body),
    )
    for i in range(6):
        exp.record({"type": "trajectory.step", "ts": i, "text": "a" * 350})
    exp.close()
    assert len(sent) >= 2
    assert all(len(body) <= 1200 for body in sent)
    delivered = [ev["ts"] for body in sent for ev in json.loads(body)["events"]]
    assert delivered == [0, 1, 2, 3, 4, 5]
    assert drops == []


def test_single_oversized_event_is_dropped_and_tallied() -> None:
    sent: list[bytes] = []
    drops: list[tuple[str, int]] = []
    exp = BatchExporter(
        endpoint="https://gw.example",
        envelope=_envelope,
        batch_size=10,
        flush_interval_s=0,
        max_body_bytes=500,
        on_drop=lambda cat, n: drops.append((cat, n)),
        transport=lambda _url, body: sent.append(body),
    )
    exp.record({"type": "trajectory.step", "ts": 1, "text": "x" * 1000})
    exp.close()
    assert sent == []
    assert drops == [("payload_too_large", 1)]


def test_transport_and_queue_drops_report_closed_categories() -> None:
    import urllib.error

    drops: list[tuple[str, int]] = []

    def fail_429(_url: str, _body: bytes) -> None:
        raise urllib.error.HTTPError("https://gw.example", 429, "rate limited", {}, None)

    exp = BatchExporter(
        endpoint="https://gw.example",
        envelope=_envelope,
        batch_size=10,
        flush_interval_s=0,
        max_queue=2,
        on_drop=lambda cat, n: drops.append((cat, n)),
        transport=fail_429,
    )
    for i in range(3):
        exp.record({"type": "tool.call", "ts": i})
    exp.close()
    assert ("queue_overflow", 1) in drops
    assert ("http_429", 2) in drops
