import asyncio
import json
import subprocess
from pathlib import Path


class DockerController:

    def __init__(self):
        self.root = Path(__file__).resolve().parents[1]

        self.command = [
            "docker", "compose",
            "--env-file", ".env",
            "-f", "deploy/docker-compose.yml",
        ]

        self.workers = ("worker1", "worker2")

    def _run(self, *args):

        result = subprocess.run(
            self.command + list(args),
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )

        return result.stdout.strip()

    async def running_workers(self):

        output = await asyncio.to_thread(
            self._run,
            "ps", "--status", "running",
            "--services",
        )

        services = set(output.splitlines())

        return [
            worker for worker in self.workers
            if worker in services
        ]

    async def start_worker(self, worker):

        if worker not in self.workers:
            raise ValueError(f"Unknown worker: {worker}")

        await asyncio.to_thread(
            self._run, "start", worker
        )

    async def stop_worker(self, worker):

        if worker not in self.workers:
            raise ValueError(f"Unknown worker: {worker}")

        await asyncio.to_thread(
            self._run, "stop", worker
        )

    async def scale_up(self):

        running = await self.running_workers()

        for worker in self.workers:
            if worker not in running:
                await self.start_worker(worker)
                return worker

        return None
