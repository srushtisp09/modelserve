# Health-Aware Failover Benchmark

## Environment
- Local Docker Compose deployment
- Two ONNX INT8 inference workers
- Dynamic batching enabled
- Health check interval: 5 seconds
- Health check timeout: 1 second

## Results

| Metric | Retry-based | Health-aware |
|---|---:|---:|
| Median latency | 4033.35 ms | 40.815 ms |
| Average latency | 4711.53 ms | 49.40 ms |
| Maximum latency | 8152.20 ms | 100.56 ms |
| Successful requests | 6/6 | 6/6 |

Median latency reduction: 98.99%.
Median latency speedup: approximately 98.8x.

## Raw health-aware failover measurements

100.56, 45.61, 29.66, 25.07, 36.02, 59.49 ms

## Recovery

- Both workers initially healthy.
- Worker 1 deliberately stopped.
- Gateway detected the unavailable worker.
- All six subsequent prediction requests succeeded.
- Worker 1 restarted and returned to healthy status.
- Gateway restart was not required.

## Limitations

Small sequential benchmark of six requests per scenario.
Latency measured after failure detection, not during detection.
Results are local measurements, not production SLA guarantees.
