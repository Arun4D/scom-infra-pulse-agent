# SCOM Infra Pulse Agent: Agentic AI Metric Predictor

A production-ready, lightweight time-series forecasting agent for System Center Operations Manager (SCOM) performance metrics. This agent ingests metric streams, aligns them to a regular grid, and uses Amazon’s **Chronos-Bolt-Tiny** (a 9-million parameter foundation model for time-series forecasting) to generate probabilistic predictions.

---

## Architecture Overview

The system is designed to run as a local edge agent or centralized pilot, utilizing a local SQLite database with a rolling 2-day First-In-First-Out (FIFO) window to bound storage complexity.

```mermaid
graph TD
    subgraph Ingestion Layer
        S[SCOM Performance Streams] -->|Ingest Every 5 Min| I[Pilot Ingestion Loop]
        I -->|Batch Writes| DB[(SQLite Database)]
    end

    subgraph Data Alignment & Cleaning
        DB -->|Query Last 2 Days| A[5-Min Grid Alignment]
        A -->|Resample & Interpolate| TS[Regular Time Series]
    end

    subgraph Inference & Prediction
        TS -->|Input Context| C[Chronos-Bolt-Tiny Pipeline]
        C -->|Quantile Forecasts: p10, p50, p90| F[Forecast Archiver]
        F -->|Batch Save| DB
    end

    subgraph Operations & Monitoring
        DB -->|Query Forecasts| L[Live Dashboard / Alerting]
    end
```

### Core Components

1. **Ingestion Loop (`main.py`)**: Simulates/receives SCOM performance metrics (CPU utilization, memory utilization, and Disk I/O rate) for 5 pilot servers.
2. **SQLite Database Manager**: Manages storage for metrics and forecasting records. It uses composite indices to optimize lookup queries and range-based pruning.
3. **Rolling FIFO Pruner**: Runs at the end of each cycle, executing a time-based query to delete metric records older than 2 days.
4. **Resampling & Alignment Engine**: Cleanses, resamples, and interpolates metrics onto a uniform 5-minute grid.
5. **Chronos Forecasting Pipeline**: Loads the `amazon/chronos-bolt-tiny` model from Hugging Face (falling back to a high-fidelity statistical forecasting engine if torch or network access is unavailable) and predicts the next 12 steps (1 hour horizon).

---

## The 5-Minute Rolling Window Strategy

Time-series foundation models like **Chronos** operate on the assumption of regularly spaced historical observations. Real-world performance metric streams (especially from SCOM agents) frequently suffer from issues such as:
* **Network Latency/Jitter**: Metrics arrive slightly before or after their schedule.
* **Temporary Agent Offline State**: Resulting in missing data blocks.
* **Duplicate Submissions**: Caused by network retries.

To address these irregularities, the agent implements a **5-Minute Grid Alignment Strategy** using Pandas before invoking the model:

1. **Time Range Extraction**: Query exactly the last 2 days (172,800 seconds) of metrics for a given `(server, metric)` pair.
2. **Datetime Indexing**: Convert Unix timestamps into a Datetime Index.
3. **Resampling (`.resample('5Min')`)**: Downsample or upsample the time series to 5-minute buckets. Duplicate entries within a bucket are averaged.
4. **Missing Value Interpolation**:
   * Linear interpolation (`.interpolate(method='linear')`) fills minor gaps.
   * Forward-fill (`.ffill()`) and Backward-fill (`.bfill()`) handle boundary gaps.
5. **FIFO Context Bounding**: The historical series is sliced to a maximum length of **576 data points** (2 days / 5 minutes) to maintain bounded context window memory and model computation constraints.

---

## Scaling to 20,000 Servers

While SQLite and a single-threaded loop are ideal for a 5-server pilot or edge deployment, scaling to **20,000 servers** (monitoring 5 metrics each, generating 12 points/hour per metric) requires transitioning to a distributed, highly decoupled architecture.

### 1. Architectural Transition

To scale to 20,000 servers, the architecture must decouple **Ingestion**, **Storage**, and **Inference**:

```mermaid
graph LR
    SCOM[20,000 SCOM Agents] -->|HTTPS / gRPC| LB[Load Balancer]
    LB --> Ingestion[Ingestion Microservices]
    Ingestion --> Kafka{Apache Kafka}
    
    Kafka --> Writer[TSDB Stream Writers]
    Writer --> TSDB[(TimescaleDB / ClickHouse)]
    
    Kafka -->|Trigger Events| Worker[Distributed Workers: Celery/Temporal]
    Worker -->|Read History| TSDB
    Worker -->|Batch Request| Triton[Triton Inference Server Cluster]
    Triton -->|Chronos GPU Cluster| Worker
    Worker -->|Save Forecasts| TSDB
```

### 2. High-Scale Technology Stack

* **Message Broker (Apache Kafka)**: Decouples the ingestion path. Agents publish to a partitions-backed Kafka topic.
* **Time-Series Database (TimescaleDB / ClickHouse)**: Replaces SQLite. TimescaleDB uses hypertables to automatically partition data by time, making rolling window deletes (dropping older chunks) a metadata-only operation rather than a heavy SQL `DELETE` transaction.
* **Inference Server (Triton Inference Server)**: Decouples model execution. The Chronos-Bolt model is deployed on a cluster of GPU-equipped instances running Triton, which handles dynamic batching, concurrent requests, and model-level optimizations (TensorRT).
* **Distributed Task Queue (Celery / Temporal.io)**: Distributes forecasting tasks across worker pools, running prediction cycles concurrently.

### 3. Resource & Bandwidth Calculus

#### Ingestion Throughput
* **Metrics count**: 20,000 servers $\times$ 5 metrics = 100,000 time series.
* **Frequency**: Ingested every 5 minutes.
* **Throughput**: 100,000 metrics / 300 seconds = **333.3 metric writes per second**.
* *Calculus*: This write load is easily handled by a single TimescaleDB or ClickHouse instance.

#### Inference Performance & GPU Requirements
* **Context size**: 576 historical points per time series.
* **Predictions**: 100,000 predictions every 5 minutes.
* **Model Model Size**: `chronos-bolt-tiny` has ~9M parameters. In `FP16` or `BF16`, the weights occupy a negligible ~18 MB of VRAM. The memory consumption is dominated by active activation tensors and context input batches.
* **Throughput Target**: 100,000 predictions / 300 seconds = **333.3 forecasts per second**.
* **GPU Capacity**:
  * Using Triton Inference Server with dynamic batching (batch size = 128) on a single **NVIDIA A10G (24GB VRAM)** GPU, `chronos-bolt-tiny` inference latency is ~3-5ms per batch.
  * 333 forecasts/sec $\div$ 128 (batch size) = 2.6 batches/sec.
  * A single NVIDIA A10G GPU can easily process 100-200 batches/sec, meaning **one GPU instance** is more than sufficient to handle the forecasting workload for 20,000 servers, with substantial head-room. We recommend a 2-node cluster for High Availability (HA).

#### Storage Size (2-Day FIFO Window)
* **Datapoint size**: Server ID (string, ~30 bytes) + Metric ID (string, ~15 bytes) + Timestamp (8 bytes) + Value (8 bytes) $\approx$ 100 bytes (with indices).
* **Datapoints per series (2 days)**: 576 points.
* **Total Points**: 100,000 series $\times$ 576 points = 57.6 Million datapoints.
* **Storage Footprint**: 57.6M $\times$ 100 bytes $\approx$ **5.76 GB of active raw data**.
* *Calculus*: Even with database indices, the total working set is under 15 GB, fitting entirely in memory for high-speed cache performance.

---

## Getting Started

### Prerequisites

* Python 3.9+
* Pip package manager

### Installation

1. Clone the repository and navigate to the folder:
   ```bash
   git clone https://github.com/arun4d/scom-infra-pulse-agent.git
   cd scom-infra-pulse-agent
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Agent

You can run the agent in different configurations using command-line arguments:

#### 1. Dry Run / Local Testing (Mock Chronos Model)
To run the agent immediately without downloading Hugging Face model weights or installing PyTorch GPU packages, pass the `--mock-chronos` flag. You can also speed up the cycle interval to 5 seconds (instead of 5 minutes) to verify database operations:
```bash
python main.py --mock-chronos --interval 5 --prediction-length 12
```

#### 2. Production Pilot Run (Real Chronos Model)
To run the agent with the real `amazon/chronos-bolt-tiny` model on the default 5-minute (300s) schedule:
```bash
python main.py
```

### CLI Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--db` | String | `scom_metrics.db` | Filepath for the SQLite database. |
| `--no-backfill` | Flag | `False` | Disables initial 2-day historical data generation. |
| `--mock-chronos` | Flag | `False` | Forces execution using the statistical mock forecasting engine. |
| `--interval` | Integer | `300` | Ingestion & alignment window frequency in seconds. |
| `--prediction-length`| Integer | `12` | Number of steps (5-min intervals) to forecast (12 steps = 1 hr). |
