# Autoscaling Benchmark

## Configuration

- Local Docker Compose deployment
- ONNX INT8 DistilBERT
- Dynamic batching enabled
- Minimum workers: 1
- Maximum workers: 2
- Target workload: 8 requests per second
- Duration: 90 seconds
- Requests scheduled: 720

## Results

| Metric | Static 1 | Static 2 | Autoscaling |
|---|---:|---:|---:|
| Successful requests | 720 | 720 | 720 |
| Dropped requests | 0 | 0 | 0 |
| Throughput (RPS) | 8.01 | 8.00 | 8.00 |
| P50 (ms) | 62 | 78 | 78 |
| P95 (ms) | 109 | 125 | 110 |
| P99 (ms) | 125 | 219 | 1297 |

## Autoscaling Lifecycle

- Sustained traffic triggered automatic scale-up.
- Worker 2 was started and reactivated.
- Both workers became available for inference.
- Capacity activation took approximately 28 seconds.
- Sustained idle traffic triggered automatic scale-down.
- Worker 2 was drained before being stopped.
- Minimum worker capacity was preserved.

## Observations

A single worker handled the tested workload successfully.
Adding workers did not reduce latency in this experiment.
Autoscaling demonstrated demand-driven capacity management,
rather than a proven throughput improvement at 8 RPS.

The first autoscaling trial completed 686 successful requests
with 34 client-side skipped submissions. The second trial
completed all 720 requests without skipped submissions.

## Limitations

- Results represent local, single-run measurements.
- Static benchmarks included warm-up requests.
- Autoscaling included worker activation overhead.
- CPU and memory resources were shared by containers.
- Higher-load capacity gains have not been established.
- Results do not represent production SLA guarantees.

## Raw Results

- bench/results/static_one.json
- bench/results/static_two.json
- bench/results/autoscaling_load.json
- bench/results/autoscaling_load_first.json
- bench/results/autoscaler_run.log
