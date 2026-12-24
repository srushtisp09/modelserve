# ModelServe

[![CI](https://github.com/srushtisp09/modelserve/actions/workflows/ci.yml/badge.svg)](https://github.com/srushtisp09/modelserve/actions/workflows/ci.yml)

**A fault-tolerant, autoscaling ML inference serving platform built for efficient CPU-based model deployment.**

ModelServe converts transformer models into optimized ONNX representations and serves predictions through an authenticated API gateway backed by multiple inference workers.

The project explores inference optimization, concurrent request batching, health-aware routing, automatic recovery, demand-driven scaling and observability.

## Key Features

- ONNX model export and validation
- Dynamic INT8 weight quantization
- Dynamic request batching
- API key authentication and rate limiting
- Concurrent round-robin load balancing
- Health-aware routing and retry-based failover
- Automatic worker recovery
- Metric-driven autoscaling with cooldown protection
- Graceful request draining before scale-down
- Prometheus metrics and provisioned Grafana dashboards
- Automated regression testing with GitHub Actions
- Reproducible Docker Compose deployment

## Architecture

```mermaid
flowchart TB
    Client[Client Applications] -->|Authenticated HTTP requests| Gateway

    subgraph Serving[Inference Serving Layer]
        Gateway[FastAPI Gateway]
        LB[Health-Aware Load Balancer]
        HM[Background Health Monitor]
        W1[Worker 1 - ONNX INT8]
        W2[Worker 2 - ONNX INT8]

        Gateway --> LB
        LB --> W1
        LB --> W2
        HM --> LB
        HM -. Health checks .-> W1
        HM -. Health checks .-> W2
    end

    subgraph Scaling[Capacity Management]
        AS[Host Autoscaler]
        Policy[Scaling Policy]
        DC[Docker Compose Controller]

        AS --> Policy
        Policy --> DC
    end

    AS -. Metrics and worker status .-> Gateway
    AS -. Drain and resume .-> Gateway
    DC -. Start and stop .-> W1
    DC -. Start and stop .-> W2

    subgraph Observability
        P[Prometheus]
        G[Grafana]
        G -->|Queries| P
    end

    P -. Scrapes metrics .-> Gateway
    P -. Scrapes metrics .-> W1
    P -. Scrapes metrics .-> W2
```

### Request Lifecycle

1. A client submits an authenticated prediction request.
2. The gateway validates the API key and applies rate limiting.
3. The load balancer selects a healthy, non-draining worker.
4. The worker queues incoming requests for dynamic batching.
5. ONNX Runtime executes inference on the padded batch.
6. Predictions are distributed back to their original requests.
7. Metrics are collected for observability and scaling decisions.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| API Gateway | FastAPI, HTTPX |
| Model | DistilBERT fine-tuned on SST-2 |
| Model Optimization | ONNX, ONNX Runtime, INT8 |
| Serving | Uvicorn, asyncio |
| Deployment | Docker Compose |
| Monitoring | Prometheus, Grafana |
| Testing | pytest |
| Continuous Integration | GitHub Actions |

## Performance Benchmarks

### Model Compression

| Metric | FP32 ONNX | INT8 ONNX |
|---|---:|---:|
| Model size | 267.96 MB | 67.39 MB |

INT8 quantization reduced the model file size by approximately **74.85%**.

### Health-Aware Failover

| Metric | Retry-based routing | Health-aware routing |
|---|---:|---:|
| Median latency | 4,033.35 ms | 40.815 ms |
| Successful requests | 6/6 | 6/6 |

Health-aware routing reduced median post-detection failover latency by approximately **98.99%** in this local experiment.

The comparison used six sequential requests after a worker had been stopped. It does not measure failure-detection latency or establish a production availability guarantee.

See [FAILOVER_BENCHMARK.md](FAILOVER_BENCHMARK.md).

### Autoscaling Comparison

Workload: 8 requests per second, 90 seconds.

| Metric | Static 1 Worker | Static 2 Workers | Autoscaling |
|---|---:|---:|---:|
| Successful requests | 720/720 | 720/720 | 720/720 |
| Dropped requests | 0 | 0 | 0 |
| Throughput | 8.01 RPS | 8.00 RPS | 8.00 RPS |
| P50 latency | 62 ms | 78 ms | 78 ms |
| P95 latency | 109 ms | 125 ms | 110 ms |
| P99 latency | 125 ms | 219 ms | 1,297 ms |

The autoscaler started a second worker under sustained traffic and subsequently removed it after the workload ended.

Worker activation took approximately 28 seconds from the scale-up decision to reactivation.

A single worker was sufficient for this particular workload. Additional workers did not improve latency, demonstrating that scaling decisions must consider resource contention, startup overhead and actual demand.

The static tests used warm-up requests, while the dynamic test included activation overhead. These single-run measurements should not be interpreted as a controlled throughput improvement or production SLA.

The first autoscaling trial also recorded 34 client-side skipped submissions out of 720 scheduled requests.

See [AUTOSCALING_BENCHMARK.md](AUTOSCALING_BENCHMARK.md) and [raw benchmark results](bench/results/).

## Quick Start

### Prerequisites

- Python 3.12
- Git
- Docker Desktop with Docker Compose v2
- Internet connectivity for the initial model and image downloads

The following commands are intended for Windows PowerShell.

### 1. Clone the Repository

```powershell
git clone https://github.com/srushtisp09/modelserve.git
cd modelserve

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

### 2. Generate Model Artifacts

```powershell
python -m converter.export_onnx
python -m converter.quantize_int8
```

The exporter downloads the pretrained sentiment classification model, converts it to ONNX and compares its logits against PyTorch.

The quantization script produces INT8 model artifacts and records a local comparison between FP32 and INT8 inference.

Generated model files are stored under:

```text
models/
??? distilbert-sst2/
??? distilbert-sst2-int8/
```

Model artifacts are not included in the Git repository. Generate them before starting the workers.

### 3. Configure Environment Variables

Create a root-level `.env` with separate randomly generated credentials:

```powershell
if (-not (Test-Path .env)) {
    $api = [guid]::NewGuid().ToString("N")
    $admin = [guid]::NewGuid().ToString("N")
    $grafana = [guid]::NewGuid().ToString("N")

    @(
        "API_KEYS=$api",
        "RATE_LIMIT_PER_MINUTE=60",
        "AUTOSCALER_ADMIN_KEY=$admin",
        "GRAFANA_ADMIN_PASSWORD=$grafana"
    ) | Set-Content .env -Encoding ascii
}
```

If a `.env` file already exists, ensure all four variables are configured.

Never commit the `.env` file or expose its credentials.

### 4. Start ModelServe

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml up -d --build
```

Check service status:

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml ps

Invoke-RestMethod http://localhost:8000/health
```

### 5. Send a Prediction Request

```powershell
$apiKey = ((Get-Content .env |
    Where-Object { $_ -match '^API_KEYS=' }) `
    -replace '^API_KEYS=', '').Split(',')[0].Trim()

$headers = @{"X-API-Key" = $apiKey}

$body = @{
    texts = @(
        "This product is excellent!",
        "This was a disappointing experience."
    )
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://localhost:8000/v1/predict" `
    -Method Post `
    -Headers $headers `
    -ContentType "application/json" `
    -Body $body | ConvertTo-Json -Depth 5
```

The API returns sentiment labels, confidence scores, worker latency and gateway latency.

## API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/v1/predict` | Authenticated batch prediction |
| GET | `/health` | Gateway health status |
| GET | `/metrics` | Prometheus metrics |
| GET | `/docs` | Interactive API documentation |

Prediction requests require the `X-API-Key` header.

Internal worker management endpoints use a separate administrative key and are intended for the autoscaler.

## Autoscaling

Start the host-side autoscaler in a separate activated Python terminal:

```powershell
python -m autoscaler.main
```

### Default Scaling Policy

| Setting | Value |
|---|---:|
| Minimum workers | 1 |
| Maximum workers | 2 |
| Scale-up threshold | 5 RPS |
| Scale-up observation period | 10 seconds |
| Scale-down threshold | 1 RPS |
| Scale-down observation period | 30 seconds |
| Scaling cooldown | 30 seconds |

The autoscaler observes prediction-attempt counters and worker availability. It controls Docker Compose from the host, avoiding the need to expose the Docker socket to application containers.

Scale-down drains a worker before stopping it. The gateway prevents draining the last available worker.

Newly started workers are reactivated only after readiness checks succeed.

### Demonstrate Dynamic Scaling

The default 60 requests-per-minute rate limit is intentionally restrictive. For a local load test, temporarily override it:

```powershell
$previousLimit = $env:RATE_LIMIT_PER_MINUTE
$env:RATE_LIMIT_PER_MINUTE = "1200"

docker compose --env-file .env -f deploy/docker-compose.yml up -d --no-deps --force-recreate gateway
```

Start the autoscaler and wait until idle capacity has scaled down to one worker.

In another activated terminal, run:

```powershell
python bench/autoscale_test.py --label demo_autoscaling --rps 8 --duration 90 --warmup 0
```

Observe scale-up, worker readiness and subsequent scale-down after the workload finishes.

Stop the autoscaler with Ctrl+C. Restore the original rate limit and recreate the gateway:

```powershell
if ($null -eq $previousLimit) {
    Remove-Item Env:RATE_LIMIT_PER_MINUTE -ErrorAction SilentlyContinue
} else {
    $env:RATE_LIMIT_PER_MINUTE = $previousLimit
}

docker compose --env-file .env -f deploy/docker-compose.yml up -d --no-deps --force-recreate gateway
```

Run the restoration commands in the same PowerShell session where the override was configured.

## Monitoring and Observability

Start the optional monitoring stack:

```powershell
$dc = @(
    "--env-file", ".env",
    "-f", "deploy/docker-compose.yml",
    "-f", "deploy/docker-compose.monitoring.yml"
)

docker compose @dc up -d prometheus grafana
```

| Service | Address |
|---|---|
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| ModelServe dashboard | http://localhost:3000/d/modelserve-overview/ |

Log into Grafana as `admin` using the configured `GRAFANA_ADMIN_PASSWORD`.

The automatically provisioned dashboard includes:

- Healthy worker count
- Prediction attempt throughput
- Traffic distribution per worker
- P50, P95 and P99 gateway latency
- Upstream latency
- HTTP response codes
- Rate-limited requests
- Upstream errors
- Worker health history

Prometheus scrapes metrics every five seconds. Both monitoring services use persistent storage and expose their ports on the local loopback interface.

Gateway HTTP metrics include non-prediction requests, and upstream attempt counters include retries. Dashboard percentiles are histogram-based estimates.

## Testing and Continuous Integration

Install the runtime and testing dependencies without the model conversion toolchain:

```powershell
python -m pip install -r requirements-ci.txt
python -m pytest -q tests
```

The project has recorded **50 passing automated tests locally**, with a successful GitHub Actions workflow.

Test coverage includes:

- Gateway authentication and request validation
- Round-robin routing
- Concurrent load balancing
- Dynamic batching and inference error propagation
- Health monitoring and stale-probe protection
- Worker draining and reactivation
- Availability protection
- Scaling thresholds and cooldown
- Metrics parsing and counter resets

The CI workflow runs on pushes and pull requests. Worker batching tests mock inference and do not require downloaded model weights.

## Repository Structure

```text
modelserve/
??? autoscaler/
??? bench/
?   ??? results/
??? converter/
??? deploy/
?   ??? docker-compose.yml
?   ??? docker-compose.monitoring.yml
?   ??? monitoring/
??? docs/
??? gateway/
??? models/
??? scripts/
??? tests/
??? worker/
??? .github/workflows/
??? requirements-ci.txt
??? requirements.txt
??? AUTOSCALING_BENCHMARK.md
??? FAILOVER_BENCHMARK.md
```

## Engineering Trade-offs

### Quantization

INT8 reduces model storage requirements and can improve CPU inference efficiency, but numerical precision and prediction quality must be evaluated.

### Dynamic Batching

Combining incoming requests can improve hardware utilization. Waiting for a batch also adds latency, especially at low request rates.

### Health-Aware Routing

Background probes reduce repeated attempts to contact unavailable workers. Probe delays and transient failures still create a detection window.

### Autoscaling

Additional capacity has an activation cost. Sustained thresholds and cooldown periods reduce unnecessary scaling operations.

### Graceful Draining

The gateway tracks active upstream requests and excludes draining workers from new routing decisions. This does not guarantee that upstream computation has finished after a client-side timeout.

## Limitations

- Designed and benchmarked on a local Docker Compose environment.
- Supports two configured inference workers in the current deployment.
- Maintains at least one worker; scale-to-zero is not implemented.
- The current model is specialized for English sentiment classification.
- Autoscaling uses upstream prediction attempts as its demand signal.
- Gateway state and rate limiting are maintained in memory.
- Does not provide multi-host high availability.
- Authentication keys and monitoring are configured for local development.
- TLS, distributed rate limiting and production secret management would be required for public deployment.
- Conversion dependencies and model revisions are not fully locked.
- Benchmark results are hardware-specific and are not production guarantees.

## Future Work

- Kubernetes deployment and Horizontal Pod Autoscaler comparison
- Broader model support
- Bounded cold-start queue and scale-to-zero
- Distributed rate limiting
- Semantic caching with correctness evaluation
- Additional sustained-load and failure-injection experiments

## Stop the Services

Stop the host autoscaler with Ctrl+C, then run:

```powershell
docker compose @dc stop
```

This stops the serving and monitoring containers while retaining their persistent storage.

## Author

Srushti

ModelServe is an engineering portfolio project focused on ML infrastructure, backend systems, performance optimization and reliability.

## Monitoring Dashboard Screenshot

![ModelServe Grafana Dashboard](docs/grafana_dashboard.png)
