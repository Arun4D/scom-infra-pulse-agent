#!/usr/bin/env python3
"""
SCOM Infra Pulse Agent - Agentic SCOM Metric Predictor
Main entrypoint containing the pilot ingestion, rolling deletion, and SLM forecasting loops.
"""

import argparse
import datetime
import logging
import os
import random
import sqlite3
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Configure logging with standard production-ready formatting
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("scom_pulse_agent.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("scom-agent")


# =====================================================================
# Configuration & Constants
# =====================================================================
PILOT_SERVERS = [
    "pilot-srv-01.prod.local",
    "pilot-srv-02.prod.local",
    "pilot-srv-03.prod.local",
    "pilot-srv-04.prod.local",
    "pilot-srv-05.prod.local"
]

METRIC_CONFIGS = {
    "cpu_utilization": {
        "unit": "%",
        "min_val": 0.0,
        "max_val": 100.0,
        "baseline_range": (20.0, 45.0),
        "diurnal_amplitude": 15.0,
        "anomaly_chance": 0.02
    },
    "memory_utilization": {
        "unit": "%",
        "min_val": 0.0,
        "max_val": 100.0,
        "baseline_range": (55.0, 75.0),
        "diurnal_amplitude": 5.0,
        "anomaly_chance": 0.005
    },
    "disk_io_rate": {
        "unit": "MB/s",
        "min_val": 0.0,
        "max_val": 500.0,
        "baseline_range": (10.0, 50.0),
        "diurnal_amplitude": 25.0,
        "anomaly_chance": 0.03
    }
}

ROLLING_WINDOW_DAYS = 2
ROLLING_WINDOW_SECONDS = ROLLING_WINDOW_DAYS * 24 * 60 * 60  # 172,800 seconds


# =====================================================================
# Database Layer
# =====================================================================
class DatabaseManager:
    """Manages SQLite operations for SCOM metrics and forecasting results."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def init_db(self):
        """Initializes database tables and performance indices."""
        logger.info(f"Initializing SQLite database at: {self.db_path}")
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    server_name TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    value REAL NOT NULL
                )
            """)
            
            # Forecasts table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    server_name TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    forecast_generated_at INTEGER NOT NULL,
                    target_timestamp INTEGER NOT NULL,
                    predicted_p10 REAL NOT NULL,
                    predicted_p50 REAL NOT NULL,
                    predicted_p90 REAL NOT NULL
                )
            """)
            
            # Performance Indices for fast querying and range-based pruning
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_metrics_lookup ON metrics(server_name, metric_name, timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_metrics_timestamp ON metrics(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_forecasts_lookup ON forecasts(server_name, metric_name, target_timestamp)")
            
            conn.commit()
        logger.info("Database schemas and indices verified successfully.")

    def insert_metrics_batch(self, data_points: List[Tuple[str, str, int, float]]):
        """Inserts multiple metric records efficiently using a transaction."""
        if not data_points:
            return
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.executemany(
                "INSERT INTO metrics (server_name, metric_name, timestamp, value) VALUES (?, ?, ?, ?)",
                data_points
            )
            conn.commit()

    def prune_old_metrics(self, current_time_epoch: int) -> int:
        """Deletes metrics older than the rolling 2-day FIFO window threshold."""
        cutoff_time = current_time_epoch - ROLLING_WINDOW_SECONDS
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM metrics WHERE timestamp < ?", (cutoff_time,))
            deleted_rows = cursor.rowcount
            conn.commit()
        return deleted_rows

    def fetch_historical_series(self, server_name: str, metric_name: str, since_timestamp: int) -> pd.DataFrame:
        """Fetches the time-series history for a specific server and metric."""
        query = """
            SELECT timestamp, value 
            FROM metrics 
            WHERE server_name = ? AND metric_name = ? AND timestamp >= ? 
            ORDER BY timestamp ASC
        """
        with self.get_connection() as conn:
            df = pd.read_sql_query(query, conn, params=(server_name, metric_name, since_timestamp))
        return df

    def insert_forecasts_batch(self, forecast_rows: List[Tuple[str, str, int, int, float, float, float]]):
        """Inserts generated forecasts in a transaction."""
        if not forecast_rows:
            return
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.executemany(
                """
                INSERT INTO forecasts 
                (server_name, metric_name, forecast_generated_at, target_timestamp, predicted_p10, predicted_p50, predicted_p90) 
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                forecast_rows
            )
            conn.commit()


# =====================================================================
# Ingestion & Data Generation Simulator
# =====================================================================
class SCOMDataSimulator:
    """Simulates production SCOM metric streams with diurnal waves and anomalies."""

    @staticmethod
    def generate_value(server_name: str, metric_name: str, timestamp_epoch: int) -> float:
        config = METRIC_CONFIGS[metric_name]
        
        # Consistent seed mapping based on server and metric name to preserve baseline uniqueness
        srv_seed = sum(ord(c) for c in server_name)
        metric_seed = sum(ord(c) for c in metric_name)
        random.seed(srv_seed + metric_seed + (timestamp_epoch // 86400)) # daily drift seed
        
        # Baselines
        base_low, base_high = config["baseline_range"]
        baseline = random.uniform(base_low, base_high)
        
        # Diurnal pattern (sine wave mimicking daily resource usage cycles peaking around 2 PM local)
        dt = datetime.datetime.fromtimestamp(timestamp_epoch, tz=datetime.timezone.utc)
        hour_fraction = dt.hour + dt.minute / 60.0
        diurnal_effect = np.sin((hour_fraction - 14.0) * np.pi / 12.0) * config["diurnal_amplitude"]
        
        # High frequency noise
        noise = np.random.normal(0.0, 2.0)
        
        # Value calculation
        val = baseline + diurnal_effect + noise
        
        # Anomaly generation (occasional metric spikes)
        random.seed(timestamp_epoch)
        if random.random() < config["anomaly_chance"]:
            # Induce a spike (e.g. server backups or sudden application workload)
            val += random.uniform(30.0, 50.0)
            logger.info(f"[SIMULATOR] Induced metric anomaly (spike) on {server_name} - {metric_name}")
            
        # Hard limits clamping
        val = max(config["min_val"], min(config["max_val"], val))
        return float(val)

    @classmethod
    def generate_batch(cls, timestamp_epoch: int) -> List[Tuple[str, str, int, float]]:
        batch = []
        for server in PILOT_SERVERS:
            for metric in METRIC_CONFIGS.keys():
                val = cls.generate_value(server, metric, timestamp_epoch)
                batch.append((server, metric, timestamp_epoch, val))
        return batch

    @classmethod
    def backfill_history(cls, db_manager: DatabaseManager, days: int, interval_sec: int):
        """Pre-populates the database with historical data to seed the Chronos model context."""
        logger.info(f"Backfilling {days} days of historical pilot data at {interval_sec}-sec intervals...")
        now_epoch = int(time.time())
        start_epoch = now_epoch - (days * 24 * 60 * 60)
        
        current_epoch = start_epoch
        batch_size = 5000
        batch_accumulator = []
        
        while current_epoch <= now_epoch:
            points = cls.generate_batch(current_epoch)
            batch_accumulator.extend(points)
            
            if len(batch_accumulator) >= batch_size:
                db_manager.insert_metrics_batch(batch_accumulator)
                batch_accumulator.clear()
                
            current_epoch += interval_sec
            
        if batch_accumulator:
            db_manager.insert_metrics_batch(batch_accumulator)
            
        logger.info("Backfill complete.")


# =====================================================================
# ML Inference Pipeline (Chronos-Bolt-Tiny)
# =====================================================================
class SCOMChronosPredictor:
    """Manages the SLM Pipeline loading, model inference, and output quantile processing."""

    def __init__(self, force_mock: bool = False):
        self.use_mock = force_mock
        self.pipeline = None
        
        if not self.use_mock:
            try:
                import torch
                from chronos import BaseChronosPipeline
                
                logger.info("Initializing SLM pipeline: amazon/chronos-bolt-tiny")
                device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info(f"Hardware accelerator target: {device.upper()}")
                
                self.pipeline = BaseChronosPipeline.from_pretrained(
                    "amazon/chronos-bolt-tiny",
                    device_map=device,
                    torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16
                )
                logger.info("Model weights loaded into memory successfully.")
            except ImportError:
                logger.warning(
                    "chronos-forecasting or torch dependencies are missing. "
                    "Enabling mock forecasting fallback engine for evaluation."
                )
                self.use_mock = True
            except Exception as e:
                logger.warning(
                    f"Could not load HuggingFace weights ({e}). "
                    "Falling back to local simulation engine."
                )
                self.use_mock = True

    def predict(self, context_values: List[float], prediction_length: int) -> Dict[str, List[float]]:
        """
        Generates predictions for a specific time-series.
        Returns: Dict containing quantile keys: 'p10', 'p50', 'p90'
        """
        if self.use_mock:
            # High-fidelity mock forecasting using local stats + auto-regressive path simulation
            import numpy as np
            history = np.array(context_values)
            
            if len(history) < 2:
                last_val = 50.0
                trend = 0.0
            else:
                last_val = history[-1]
                # Compute exponential moving average trend
                weights = np.exp(np.linspace(-1, 0, len(history)))
                weights /= weights.sum()
                trend = np.sum(np.gradient(history) * weights)
            
            # Constrain trend to prevent exploding divergence
            trend = max(-0.5, min(0.5, trend))
            
            p50 = []
            curr = last_val
            for idx in range(prediction_length):
                curr = curr + trend + np.random.normal(0.0, 1.2)
                # Keep prediction within physical bounds
                curr = max(0.0, min(100.0, curr))
                p50.append(curr)
                
            # Simulate quantile uncertainty bands widening with the forecast horizon
            p10 = [max(0.0, val - (3.0 + i * 0.4)) for i, val in enumerate(p50)]
            p90 = [min(100.0, val + (3.0 + i * 0.4)) for i, val in enumerate(p50)]
            
            # Simulate pipeline processing latency
            time.sleep(0.05)
            
            return {"p10": p10, "p50": p50, "p90": p90}
            
        else:
            import torch
            
            # Prepare tensor input. Chronos expects input tensor format: [num_series, context_length]
            context_tensor = torch.tensor([context_values], dtype=torch.float32)
            
            with torch.no_grad():
                # Perform model prediction
                # BaseChronosPipeline returns forecasts of shape [num_series, num_samples, prediction_length]
                forecast_tensor = self.pipeline.predict(context_tensor, prediction_length=prediction_length)
                
                # Reshape and extract sample distribution to construct quantiles
                samples = forecast_tensor[0].cpu().numpy() # [num_samples, prediction_length]
                p10 = np.percentile(samples, 10, axis=0).tolist()
                p50 = np.percentile(samples, 50, axis=0).tolist()
                p90 = np.percentile(samples, 90, axis=0).tolist()
                
                return {"p10": p10, "p50": p50, "p90": p90}


# =====================================================================
# Main Orchestration Loop & 5-Min Rolling Window Strategy
# =====================================================================
def run_agentic_loop(db_manager: DatabaseManager, predictor: SCOMChronosPredictor, interval_sec: int, prediction_length: int):
    """
    Main orchestration loop representing the 5-server pilot:
    1. Ingestion of live SCOM metrics (every 5-minutes)
    2. Rolling deletion logic maintaining the 2-day FIFO database window
    3. Live resample-alignment (5-minute rolling window strategy)
    4. Chronos model inference and storage of predictions
    """
    logger.info("Initializing Agentic AI Pulse Agent control loop...")
    logger.info(f"Execution Interval: {interval_sec}s | Forecast Horizon: {prediction_length} steps")
    
    try:
        while True:
            current_time = int(time.time())
            readable_time = datetime.datetime.fromtimestamp(current_time).strftime('%Y-%m-%d %H:%M:%S')
            logger.info(f"--- Starting Processing Loop Cycle: {readable_time} ---")
            
            # Step 1: Live Ingestion Simulation
            logger.info("Ingesting metrics for 5 pilot servers...")
            live_batch = SCOMDataSimulator.generate_batch(current_time)
            db_manager.insert_metrics_batch(live_batch)
            logger.info(f"Ingested {len(live_batch)} metric entries into SCOM SQLite database.")
            
            # Step 2: Rolling FIFO Deletion Logic
            logger.info("Enforcing rolling 2-day FIFO database boundary...")
            pruned_count = db_manager.prune_old_metrics(current_time)
            logger.info(f"FIFO deletion complete. Removed {pruned_count} historical database rows.")
            
            # Step 3: Align and Forecast Loop
            forecast_inserts = []
            
            for server in PILOT_SERVERS:
                for metric in METRIC_CONFIGS.keys():
                    # Get historical data for the last 2 days
                    since_epoch = current_time - ROLLING_WINDOW_SECONDS
                    df = db_manager.fetch_historical_series(server, metric, since_epoch)
                    
                    if df.empty or len(df) < 12:
                        logger.warning(f"Insufficient history for {server} - {metric}. Skipping prediction.")
                        continue
                    
                    # --- 5-Minute Rolling Window Strategy (Alignment & Resampling) ---
                    # Time-series models like Chronos require regularly spaced data.
                    # Raw SCOM agent streams can arrive out of order, delayed, or contain gaps.
                    # We cast the raw SQL outputs onto an exact time-series grid.
                    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
                    df.set_index('datetime', inplace=True)
                    
                    # Resample onto regular grid interval (e.g. 5-minute ticks '5T' / '5Min')
                    resampled = df['value'].resample(f'{interval_sec}S').mean()
                    
                    # Linearly interpolate gaps and forward-fill any remaining NaNs
                    aligned_series = resampled.interpolate(method='linear').ffill().bfill()
                    
                    # Convert values list for input to Chronos (context window)
                    context_data = aligned_series.tolist()
                    
                    # Enforce max context size of 2 days to maintain fixed FIFO complexity
                    max_context_size = int(ROLLING_WINDOW_SECONDS / interval_sec)
                    if len(context_data) > max_context_size:
                        context_data = context_data[-max_context_size:]
                    
                    # Step 4: Run Chronos Inference
                    try:
                        t0 = time.time()
                        forecast = predictor.predict(context_data, prediction_length=prediction_length)
                        inference_latency = time.time() - t0
                        
                        logger.debug(
                            f"Model inference completed for {server} [{metric}]. "
                            f"Context: {len(context_data)} points | Latency: {inference_latency:.3f}s"
                        )
                        
                        # Generate forecast timestamps based on the aligned series last time
                        last_timestamp = int(aligned_series.index[-1].timestamp())
                        
                        for step_idx in range(prediction_length):
                            target_time = last_timestamp + ((step_idx + 1) * interval_sec)
                            forecast_inserts.append((
                                server,
                                metric,
                                current_time,
                                target_time,
                                forecast["p10"][step_idx],
                                forecast["p50"][step_idx],
                                forecast["p90"][step_idx]
                            ))
                            
                    except Exception as e:
                        logger.error(f"Prediction failed for {server} - {metric}: {e}", exc_info=True)
            
            # Batch save forecasts
            if forecast_inserts:
                db_manager.insert_forecasts_batch(forecast_inserts)
                logger.info(f"Generated and archived {len(forecast_inserts)} forecast points to database.")
                
                # Print a neat console dashboard of the latest predictions
                print_console_dashboard(live_batch, forecast_inserts)
            
            # Wait for next ingestion interval
            logger.info(f"Sleeping for {interval_sec} seconds before next ingestion cycle...")
            time.sleep(interval_sec)
            
    except KeyboardInterrupt:
        logger.info("Agent termination requested by user. Cleaning resources and shutting down.")
    except Exception as e:
        logger.critical(f"Pulse Agent crashed due to unhandled exception: {e}", exc_info=True)


def print_console_dashboard(live_batch: List[Tuple[str, str, int, float]], forecasts: List[Tuple[str, str, int, int, float, float, float]]):
    """Prints a beautiful summary of current SCOM performance metrics and forecasts."""
    print("\n" + "=" * 80)
    print(" SCOM INFRA PULSE AGENT - LIVE DASHBOARD SUMMARY".center(80))
    print("=" * 80)
    
    # Map latest values
    latest_vals = {}
    for server, metric, ts, val in live_batch:
        if server not in latest_vals:
            latest_vals[server] = {}
        latest_vals[server][metric] = val
        
    # Map target p50 forecast values
    forecast_vals = {}
    for server, metric, gen_ts, target_ts, p10, p50, p90 in forecasts:
        # Just grab the first step (next 5 min forecast) for the dashboard overview
        if server not in forecast_vals:
            forecast_vals[server] = {}
        if metric not in forecast_vals[server]:
            forecast_vals[server][metric] = (p10, p50, p90)

    print(f"{'Server Name':<28} | {'CPU (Live -> Next)':<18} | {'MEM (Live -> Next)':<18} | {'DISK (Live -> Next)'}")
    print("-" * 80)
    
    for server in PILOT_SERVERS:
        # CPU
        cpu_live = latest_vals.get(server, {}).get("cpu_utilization", 0.0)
        cpu_f = forecast_vals.get(server, {}).get("cpu_utilization", (0.0, 0.0, 0.0))
        cpu_str = f"{cpu_live:.1f}% -> {cpu_f[1]:.1f}%"
        
        # MEM
        mem_live = latest_vals.get(server, {}).get("memory_utilization", 0.0)
        mem_f = forecast_vals.get(server, {}).get("memory_utilization", (0.0, 0.0, 0.0))
        mem_str = f"{mem_live:.1f}% -> {mem_f[1]:.1f}%"
        
        # DISK
        disk_live = latest_vals.get(server, {}).get("disk_io_rate", 0.0)
        disk_f = forecast_vals.get(server, {}).get("disk_io_rate", (0.0, 0.0, 0.0))
        disk_str = f"{disk_live:.1f}M -> {disk_f[1]:.1f}M"
        
        # Truncate server name for neat column print
        short_srv = server.split(".")[0]
        print(f"{short_srv:<28} | {cpu_str:<18} | {mem_str:<18} | {disk_str}")
        
    print("=" * 80 + "\n")


# =====================================================================
# CLI Entrypoint
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SCOM Infra Pulse Agent: ML-driven metric predictor.")
    parser.add_argument(
        "--db", 
        type=str, 
        default="scom_metrics.db", 
        help="Path to the SQLite database file (default: scom_metrics.db)"
    )
    parser.add_argument(
        "--no-backfill", 
        action="store_true", 
        help="Disable automatic 2-day historical data backfill on empty database"
    )
    parser.add_argument(
        "--mock-chronos", 
        action="store_true", 
        help="Force execution with the mock statistical forecasting engine rather than loading Hugging Face weights"
    )
    parser.add_argument(
        "--interval", 
        type=int, 
        default=300, 
        help="Agent ingestion and alignment interval in seconds (default: 300 seconds)"
    )
    parser.add_argument(
        "--prediction-length", 
        type=int, 
        default=12, 
        help="Number of steps (prediction horizon) to forecast (default: 12 steps = 1 hour)"
    )
    
    args = parser.parse_args()
    
    # Instantiate database manager
    db_mgr = DatabaseManager(args.db)
    
    # Handle backfill if the metrics table has no data
    if not args.no_backfill:
        with db_mgr.get_connection() as conn:
            c = conn.cursor()
            c.execute("SELECT COUNT(*) FROM metrics")
            row_count = c.fetchone()[0]
            
        if row_count == 0:
            logger.info("Empty database detected. Initiating historical backfill to populate baseline...")
            SCOMDataSimulator.backfill_history(db_mgr, days=ROLLING_WINDOW_DAYS, interval_sec=args.interval)
        else:
            logger.info(f"Database contains {row_count} existing metric records. Skipping backfill.")

    # Initialize prediction pipeline
    predictor = SCOMChronosPredictor(force_mock=args.mock_chronos)
    
    # Start loop
    run_agentic_loop(db_mgr, predictor, interval_sec=args.interval, prediction_length=args.prediction_length)
