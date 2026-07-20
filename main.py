#!/usr/bin/env python3
"""
SCOM Infra Pulse Agent - Agentic SCOM Metric Predictor.
This file implements the IAgent plugin interface similar to the slm-enterprise-ai-platform agent structure,
while preserving standalone execution capabilities.
"""

import argparse
import datetime
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Load SCOM tools and configs
from tools import (
    DatabaseManager,
    SCOMChronosPredictor,
    SCOMDataSimulator,
    METRIC_CONFIGS,
    PILOT_SERVERS,
    ROLLING_WINDOW_DAYS,
    ROLLING_WINDOW_SECONDS,
)
from prompts import SCOM_EXPLAINER_SYSTEM_PROMPT, SCOM_EXPLAINER_USER_PROMPT

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("scom_pulse_agent.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("scom-agent")

# Attempt to import platform base class; fallback to dummy class if running standalone
try:
    from app.services.plugin_manager import IAgent
except ImportError:
    class IAgent:  # type: ignore
        """Fallback base class when run outside the Enterprise AI Platform."""
        pass


# =====================================================================
# SCOM Pulse Agent Plugin Class (Platform Re-usable Structure)
# =====================================================================
class SCOMPulseAgent(IAgent):
    """
    SCOM Pulse Agent plugin implementing capabilities to forecast and
    diagnose System Center Operations Manager infrastructure health trends.
    """

    def __init__(self):
        self.name = "scom_agent"
        self.version = "1.0.0"
        self._slm_service: Any = None
        self.db_manager = DatabaseManager()
        self.predictor = None

    def set_slm_service(self, service: Any) -> None:
        """Receive platform-injected SLM Service."""
        self._slm_service = service

    def can_handle(self, intent: str) -> bool:
        """Check if this agent is designed to handle the user's intent."""
        normalized = intent.lower()
        keywords = {
            "scom", "metric", "cpu_utilization", "memory_utilization", 
            "disk_io", "forecast", "chronos", "predictor", "pulse"
        }
        
        # Local keyword match
        if any(kw in normalized for kw in keywords):
            return True

        # Use SLM classification if available
        if self._slm_service is not None and getattr(self._slm_service, "available", False):
            result = self._slm_service.classify_intent_sync(
                intent,
                [
                    ("scom_agent", "Ingest and forecast SCOM server metrics, CPU/memory trend predictions, anomalies"),
                    ("other_agent", "Other tasks not related to server metrics or SCOM systems")
                ]
            )
            if result == "scom_agent":
                return True

        return False

    async def plan(self, intent: str, context: dict) -> dict:
        """Decompose incoming request into discrete ingestion, pruning, or forecasting tasks."""
        logger.info(f"SCOM Agent planning for: '{intent}'")
        normalized = intent.lower()
        
        action = "forecast"
        steps = [
            "Initialize connection to SQLite database",
            "Fetch recent SCOM server metric history",
            "Align series values to a uniform 5-minute sampling grid",
            "Run Amazon Chronos-Bolt-Tiny SLM forecasting",
            "Store generated forecasts and return diagnostic assessment"
        ]
        
        if "ingest" in normalized or "simulate" in normalized:
            action = "ingestion"
            steps = [
                "Generate SCOM metric points for 5 pilot servers",
                "Batch write points to SQLite database",
                "Apply rolling 2-day FIFO database pruning rules"
            ]
        elif "prune" in normalized or "delete" in normalized:
            action = "pruning"
            steps = [
                "Calculate cutoff timestamp for rolling 2-day window",
                "Prune metrics table using FIFO constraints"
            ]

        return {
            "status": "success",
            "steps": steps,
            "context": {
                "action": action,
                "query": intent,
                "server_name": context.get("server_name") or self._extract_server(normalized),
                "metric_name": context.get("metric_name") or self._extract_metric(normalized),
                "db_path": context.get("db_path") or "scom_metrics.db"
            }
        }

    async def execute(self, plan: dict) -> dict:
        """Executes the mapped SCOM agent tasks."""
        if plan.get("status") != "success":
            return {"status": "failed", "error": "Invalid plan input"}

        ctx = plan.get("context", {})
        action = ctx.get("action", "forecast")
        
        # Ensure predictor is initialized
        if self.predictor is None:
            self.predictor = SCOMChronosPredictor()

        # Database re-bound if custom path passed
        if ctx.get("db_path") and ctx["db_path"] != self.db_manager.db_path:
            self.db_manager = DatabaseManager(ctx["db_path"])

        current_time = int(time.time())

        if action == "ingestion":
            live_batch = SCOMDataSimulator.generate_batch(current_time)
            self.db_manager.insert_metrics_batch(live_batch)
            pruned_count = self.db_manager.prune_old_metrics(current_time)
            
            return {
                "status": "success",
                "result": {
                    "action": "ingestion",
                    "inserted_records": len(live_batch),
                    "pruned_records": pruned_count,
                    "timestamp": current_time
                }
            }

        elif action == "pruning":
            pruned_count = self.db_manager.prune_old_metrics(current_time)
            return {
                "status": "success",
                "result": {
                    "action": "pruning",
                    "pruned_records": pruned_count,
                    "timestamp": current_time
                }
            }

        else: # "forecast" action
            server = ctx.get("server_name") or PILOT_SERVERS[0]
            metric = ctx.get("metric_name") or list(METRIC_CONFIGS.keys())[0]
            
            # Fetch last 2 days metrics
            since_epoch = current_time - ROLLING_WINDOW_SECONDS
            df = self.db_manager.fetch_historical_series(server, metric, since_epoch)
            
            if df.empty or len(df) < 12:
                return {
                    "status": "failed",
                    "error": f"Insufficient historical series for {server} - {metric} (found {len(df)} points, need >= 12)"
                }
            
            # 5-Min rolling window alignment strategy
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
            df.set_index('datetime', inplace=True)
            resampled = df['value'].resample('300S').mean()
            aligned_series = resampled.interpolate(method='linear').ffill().bfill()
            context_data = aligned_series.tolist()
            
            # Enforce max context size
            max_context_size = 576  # 2 days / 5 min
            if len(context_data) > max_context_size:
                context_data = context_data[-max_context_size:]

            # Run prediction
            prediction_length = 12 # next 1 hour (12 * 5min)
            forecast = self.predictor.predict(context_data, prediction_length=prediction_length)
            
            # Archive forecast records
            forecast_rows = []
            last_timestamp = int(aligned_series.index[-1].timestamp())
            for idx in range(prediction_length):
                target_time = last_timestamp + ((idx + 1) * 300)
                forecast_rows.append((
                    server,
                    metric,
                    current_time,
                    target_time,
                    forecast["p10"][idx],
                    forecast["p50"][idx],
                    forecast["p90"][idx]
                ))
            self.db_manager.insert_forecasts_batch(forecast_rows)
            
            # Generate SLM Diagnostics explanation if platform LLM service is active
            diagnostics = await self._generate_diagnostics(server, metric, context_data, forecast)

            return {
                "status": "success",
                "result": {
                    "action": "forecast",
                    "server_name": server,
                    "metric_name": metric,
                    "unit": METRIC_CONFIGS[metric]["unit"],
                    "history": {
                        "mean": float(np.mean(context_data)),
                        "max": float(np.max(context_data)),
                        "min": float(np.min(context_data)),
                        "last": float(context_data[-1])
                    },
                    "forecast": {
                        "p10": forecast["p10"],
                        "p50": forecast["p50"],
                        "p90": forecast["p90"]
                    },
                    "diagnostics": diagnostics
                }
            }

    async def summarize(self, result: dict) -> str:
        """Generates a Markdown diagnostic report summary of execution results."""
        if result.get("status") != "success":
            return f"### SCOM Pulse Agent Error\n\nExecution failed: {result.get('error', 'Unknown Error')}"

        data = result.get("result", {})
        action = data.get("action")

        if action == "ingestion":
            return (
                f"### SCOM Ingestion Summary\n\n"
                f"* **Status**: Metrics Ingested Successfully\n"
                f"* **Records Added**: {data['inserted_records']}\n"
                f"* **FIFO Pruned**: {data['pruned_records']} obsolete rows removed\n"
                f"* **Database Epoch**: {data['timestamp']}"
            )
        elif action == "pruning":
            return (
                f"### SCOM Database Maintenance\n\n"
                f"* **Action**: 2-Day FIFO Rolling Deletion\n"
                f"* **Rows Pruned**: {data['pruned_records']} records removed from metrics store"
            )
        else:
            hist = data["history"]
            fc = data["forecast"]
            unit = data["unit"]
            
            # Construct a small text representation of prediction
            fc_lines = []
            for i, p50_val in enumerate(fc["p50"][:4]): # first 20 minutes
                time_offset = (i + 1) * 5
                fc_lines.append(f"  * +{time_offset} mins: {p50_val:.1f}{unit} (Range: {fc['p10'][i]:.1f} - {fc['p90'][i]:.1f})")
            fc_summary = "\n".join(fc_lines)

            summary_md = (
                f"## SCOM Diagnostic Report: {data['server_name']} - {data['metric_name']}\n\n"
                f"### Metric Overview\n"
                f"* **Last Observed Value**: {hist['last']:.2f}{unit}\n"
                f"* **Historical Peak (2-Day)**: {hist['max']:.2f}{unit}\n"
                f"* **Historical Mean (2-Day)**: {hist['mean']:.2f}{unit}\n\n"
                f"### Chronos Forecast Summary (Next 20 Mins)\n"
                f"{fc_summary}\n\n"
                f"{data['diagnostics']}"
            )
            return summary_md

    def _extract_server(self, query: str) -> str:
        for s in PILOT_SERVERS:
            if s.split(".")[0] in query:
                return s
        return PILOT_SERVERS[0]

    def _extract_metric(self, query: str) -> str:
        for m in METRIC_CONFIGS.keys():
            if m in query or m.replace("_", " ") in query:
                return m
        return "cpu_utilization"

    async def _generate_diagnostics(self, server: str, metric: str, context_data: List[float], forecast: dict) -> str:
        """Call platform SLM Service to generate diagnostic assessments, or fallback to local heuristics."""
        hist_mean = float(np.mean(context_data))
        hist_max = float(np.max(context_data))
        hist_min = float(np.min(context_data))
        last_val = float(context_data[-1])
        pred_mean = float(np.mean(forecast["p50"]))
        pred_p10 = float(np.mean(forecast["p10"]))
        pred_p90 = float(np.mean(forecast["p90"]))
        pred_max_p90 = float(np.max(forecast["p90"]))
        unit = METRIC_CONFIGS[metric]["unit"]

        formatted_user = SCOM_EXPLAINER_USER_PROMPT.format(
            server_name=server,
            metric_name=metric,
            unit=unit,
            hist_mean=hist_mean,
            hist_max=hist_max,
            hist_min=hist_min,
            last_val=last_val,
            pred_mean=pred_mean,
            pred_p10=pred_p10,
            pred_p90=pred_p90,
            pred_max_p90=pred_max_p90
        )

        # If platform LLM service is available, invoke it
        if self._slm_service is not None and getattr(self._slm_service, "available", False):
            try:
                response = await self._slm_service.call_llm_async(
                    system_prompt=SCOM_EXPLAINER_SYSTEM_PROMPT,
                    user_prompt=formatted_user
                )
                return response
            except Exception as e:
                logger.error(f"Platform SLM call failed: {e}")

        # Static rule-based diagnostics fallback (Offline/CLI mode)
        threat_level = "Low"
        risks = []
        mitigations = []

        if metric == "cpu_utilization":
            if pred_max_p90 > 90.0:
                threat_level = "High"
                risks.append("Steep workload trends suggest the CPU will hit saturating limits (90%+) within the hour.")
                mitigations.extend([
                    "Identify heavy user threads using SCOM Task 'Get List of Running Processes'.",
                    "Verify if server requires scale-up (vCPU allocation increase).",
                    "Reschedule cluster background processes or backup tasks."
                ])
            elif pred_mean > 70.0:
                threat_level = "Medium"
                risks.append("Sustained high utilization forecasted. Performance headroom is constrained.")
                mitigations.extend([
                    "Examine Application Pools for memory leaks or thread locking.",
                    "Verify SCOM alert rule configuration to avoid alert storms."
                ])
            else:
                risks.append("System load is running within normal corporate operational margins.")
                mitigations.append("Maintain standard active performance monitoring.")
                
        elif metric == "memory_utilization":
            if pred_max_p90 > 95.0:
                threat_level = "High"
                risks.append("Critical risk of Out-Of-Memory (OOM) crashes and system paging. Swapping will cause latency spikes.")
                mitigations.extend([
                    "Inspect Java Virtual Machine heap allocations or database buffer caches.",
                    "Force a memory dump of culprit processes or recycle resource-heavy Application Pools."
                ])
            elif pred_mean > 85.0:
                threat_level = "Medium"
                risks.append("Elevated persistent memory consumption. Minimal buffer remains for burst operations.")
                mitigations.append("Monitor swap memory metrics and identify caching allocation leaks.")
            else:
                risks.append("Memory footprint remains within safe operational baselines.")
                mitigations.append("No active mitigations required.")
                
        else: # disk_io_rate
            if pred_max_p90 > 400.0:
                threat_level = "High"
                risks.append("Projected disk write IOPS are peaking, threatening disk controller queue queues.")
                mitigations.extend([
                    "Identify culprit filesystems using SCOM Task 'Check Disk Usage'.",
                    "Verify database query execution plans for full table scans.",
                    "Inspect system logs for rapid write log-rotation cycles."
                ])
            elif pred_mean > 250.0:
                threat_level = "Medium"
                risks.append("Elevated disk I/O activity. May cause minor transactional commit delays.")
                mitigations.append("Check filesystem fragmentation and check if database transactional logs need shrinking.")
            else:
                risks.append("Disk input/output rates are healthy and stable.")
                mitigations.append("Ensure storage volume health checks continue.")

        mitigations_str = "\n".join([f"* {m}" for m in mitigations])
        
        fallback_report = (
            f"### Statistical Diagnostics (Fallback Engine)\n\n"
            f"* **Threat Level**: **{threat_level}**\n"
            f"* **Resource Risks**: {'. '.join(risks)}\n"
            f"* **Suggested Mitigations & Remediation**:\n{mitigations_str}"
        )
        return fallback_report


# =====================================================================
# Main Orchestration Loop (Standalone CLI Mode)
# =====================================================================
def run_standalone_loop(db_manager: DatabaseManager, predictor: SCOMChronosPredictor, interval_sec: int, prediction_length: int):
    """Orchestrates simulated real-time SCOM metric collection, FIFO pruning, and forecasting."""
    logger.info("Initializing Agentic AI Pulse Agent standalone control loop...")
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
                    
                    # 5-Minute Rolling Window Strategy (Alignment & Resampling)
                    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
                    df.set_index('datetime', inplace=True)
                    
                    # Resample onto regular grid interval (e.g. 5-minute ticks '5T' / '5Min')
                    resampled = df['value'].resample(f'{interval_sec}S').mean()
                    
                    # Linearly interpolate gaps and forward-fill any remaining NaNs
                    aligned_series = resampled.interpolate(method='linear').ffill().bfill()
                    
                    # Convert values list for input to Chronos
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
                
                # Print dashboard output
                print_console_dashboard(live_batch, forecast_inserts)
            
            # Wait for next ingestion interval
            logger.info(f"Sleeping for {interval_sec} seconds before next ingestion cycle...")
            time.sleep(interval_sec)
            
    except KeyboardInterrupt:
        logger.info("Agent termination requested by user. Cleaning resources and shutting down.")
    except Exception as e:
        logger.critical(f"Pulse Agent crashed due to unhandled exception: {e}", exc_info=True)


def print_console_dashboard(live_batch: List[Tuple[str, str, int, float]], forecasts: List[Tuple[str, str, int, int, float, float, float]]):
    """Prints a beautiful summary of SCOM performance metrics and predictions."""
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
        if server not in forecast_vals:
            forecast_vals[server] = {}
        if metric not in forecast_vals[server]:
            forecast_vals[server][metric] = (p10, p50, p90)

    print(f"{'Server Name':<28} | {'CPU (Live -> Next)':<18} | {'MEM (Live -> Next)':<18} | {'DISK (Live -> Next)'}")
    print("-" * 80)
    
    for server in PILOT_SERVERS:
        cpu_live = latest_vals.get(server, {}).get("cpu_utilization", 0.0)
        cpu_f = forecast_vals.get(server, {}).get("cpu_utilization", (0.0, 0.0, 0.0))
        cpu_str = f"{cpu_live:.1f}% -> {cpu_f[1]:.1f}%"
        
        mem_live = latest_vals.get(server, {}).get("memory_utilization", 0.0)
        mem_f = forecast_vals.get(server, {}).get("memory_utilization", (0.0, 0.0, 0.0))
        mem_str = f"{mem_live:.1f}% -> {mem_f[1]:.1f}%"
        
        disk_live = latest_vals.get(server, {}).get("disk_io_rate", 0.0)
        disk_f = forecast_vals.get(server, {}).get("disk_io_rate", (0.0, 0.0, 0.0))
        disk_str = f"{disk_live:.1f}M -> {disk_f[1]:.1f}M"
        
        short_srv = server.split(".")[0]
        print(f"{short_srv:<28} | {cpu_str:<18} | {mem_str:<18} | {disk_str}")
        
    print("=" * 80 + "\n")


# =====================================================================
# Standalone CLI Block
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
    run_standalone_loop(db_mgr, predictor, interval_sec=args.interval, prediction_length=args.prediction_length)
