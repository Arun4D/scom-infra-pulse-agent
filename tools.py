import datetime
import logging
import os
import random
import sqlite3
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# Load local config.yaml dynamically
CONFIG = {}
try:
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            CONFIG = yaml.safe_load(f) or {}
except Exception as e:
    logger.error(f"Failed to load config.yaml in SCOM agent tools: {e}")

# Retrieve variables with fallbacks
PILOT_SERVERS = CONFIG.get("pilot_servers", [
    "pilot-srv-01.prod.local",
    "pilot-srv-02.prod.local",
    "pilot-srv-03.prod.local",
    "pilot-srv-04.prod.local",
    "pilot-srv-05.prod.local"
])

METRIC_CONFIGS = CONFIG.get("metrics", {
    "cpu_utilization": {
        "unit": "%",
        "min_val": 0.0,
        "max_val": 100.0,
        "baseline_range": [20.0, 45.0],
        "diurnal_amplitude": 15.0,
        "anomaly_chance": 0.02
    },
    "memory_utilization": {
        "unit": "%",
        "min_val": 0.0,
        "max_val": 100.0,
        "baseline_range": [55.0, 75.0],
        "diurnal_amplitude": 5.0,
        "anomaly_chance": 0.005
    },
    "disk_io_rate": {
        "unit": "MB/s",
        "min_val": 0.0,
        "max_val": 500.0,
        "baseline_range": [10.0, 50.0],
        "diurnal_amplitude": 25.0,
        "anomaly_chance": 0.03
    }
})

DB_CONFIG = CONFIG.get("database", {})
DB_PATH = DB_CONFIG.get("db_path", "scom_metrics.db")
ROLLING_WINDOW_DAYS = DB_CONFIG.get("rolling_window_days", 2)
ROLLING_WINDOW_SECONDS = ROLLING_WINDOW_DAYS * 24 * 60 * 60

FORECAST_CONFIG = CONFIG.get("forecasting", {})
MODEL_ID = FORECAST_CONFIG.get("model_id", "amazon/chronos-bolt-tiny")
FORCE_MOCK = FORECAST_CONFIG.get("force_mock", False)


# =====================================================================
# Database Layer
# =====================================================================
class DatabaseManager:
    """Manages SQLite operations for SCOM metrics and forecasting results."""

    def __init__(self, db_path: str = DB_PATH):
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
    """Simulates SCOM metric streams with diurnal waves and anomalies."""

    @staticmethod
    def generate_value(server_name: str, metric_name: str, timestamp_epoch: int) -> float:
        config = METRIC_CONFIGS.get(metric_name)
        if not config:
            return 0.0
        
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
    def backfill_history(cls, db_manager: DatabaseManager, days: int = ROLLING_WINDOW_DAYS, interval_sec: int = 300):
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

    def __init__(self, force_mock: bool = FORCE_MOCK):
        self.use_mock = force_mock
        self.pipeline = None
        
        if not self.use_mock:
            try:
                import torch
                from chronos import BaseChronosPipeline
                
                logger.info(f"Initializing SLM pipeline: {MODEL_ID}")
                device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info(f"Hardware accelerator target: {device.upper()}")
                
                self.pipeline = BaseChronosPipeline.from_pretrained(
                    MODEL_ID,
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
