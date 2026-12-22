"""Tests for worker dynamic request batching."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("transformers")
pytest.importorskip("onnxruntime")

from worker import server


def _run(coroutine: Any) -> Any:
    """Run a coroutine in a new event loop."""
    return asyncio.run(coroutine)


def test_batcher_combines_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """The batcher combines requests and splits their results."""
    async def scenario() -> None:
        app = SimpleNamespace(
            state=SimpleNamespace(tokenizer=object(), session=object())
        )
        queue: asyncio.Queue[server.QueuedRequest] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        first_future = loop.create_future()
        second_future = loop.create_future()
        queue.put_nowait(
            server.QueuedRequest(["one"], first_future, time.perf_counter())
        )
        queue.put_nowait(
            server.QueuedRequest(
                ["two", "three"], second_future, time.perf_counter()
            )
        )

        seen_texts: list[list[str]] = []

        def infer(texts: list[str], *_: object) -> list[server.Prediction]:
            seen_texts.append(texts)
            return [
                server.Prediction(label="POSITIVE", score=1.0)
                for _ in texts
            ]

        async def run_in_threadpool(
            function: Any, *args: object
        ) -> list[server.Prediction]:
            return function(*args)

        monkeypatch.setattr(server, "infer_batch", infer)
        monkeypatch.setattr(server, "run_in_threadpool", run_in_threadpool)
        task = asyncio.create_task(
            server.batch_requests(app, queue, max_batch_size=3, max_batch_wait_seconds=1)
        )

        first_results, second_results = await asyncio.gather(
            first_future, second_future
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert seen_texts == [["one", "two", "three"]]
        assert len(first_results) == 1
        assert len(second_results) == 2

    _run(scenario())


def test_batcher_sets_inference_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """An inference failure is propagated to every request in the batch."""
    async def scenario() -> None:
        app = SimpleNamespace(
            state=SimpleNamespace(tokenizer=object(), session=object())
        )
        queue: asyncio.Queue[server.QueuedRequest] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        futures = [loop.create_future(), loop.create_future()]
        for future in futures:
            queue.put_nowait(
                server.QueuedRequest(["text"], future, time.perf_counter())
            )

        async def run_in_threadpool(
            function: Any, *args: object
        ) -> list[server.Prediction]:
            return function(*args)

        def infer(*_: object) -> list[server.Prediction]:
            raise RuntimeError("inference failed")

        monkeypatch.setattr(server, "infer_batch", infer)
        monkeypatch.setattr(server, "run_in_threadpool", run_in_threadpool)
        task = asyncio.create_task(
            server.batch_requests(app, queue, max_batch_size=2, max_batch_wait_seconds=1)
        )

        for future in futures:
            with pytest.raises(RuntimeError, match="inference failed"):
                await future
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    _run(scenario())
