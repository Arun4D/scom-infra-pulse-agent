import unittest
import os
import sys
import time

# Ensure current directory is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main import SCOMPulseAgent
from tools import DatabaseManager, SCOMDataSimulator, SCOMChronosPredictor


class TestSCOMPulseAgent(unittest.TestCase):
    
    def setUp(self):
        # Use an in-memory SQLite database or a test database path
        self.test_db = "test_scom_metrics.db"
        self.agent = SCOMPulseAgent()
        self.agent.db_manager = DatabaseManager(self.test_db)
        
    def tearDown(self):
        # Clean up database files
        if os.path.exists(self.test_db):
            try:
                os.remove(self.test_db)
            except OSError:
                pass

    def test_can_handle(self):
        self.assertTrue(self.agent.can_handle("Can you forecast SCOM metrics?"))
        self.assertTrue(self.agent.can_handle("check cpu_utilization and predict trends"))
        self.assertFalse(self.agent.can_handle("provision a new virtual machine"))

    async def test_planning_and_execution(self):
        # Test backfill / simulation step
        context = {"db_path": self.test_db}
        plan_ingest = await self.agent.plan("Simulate Live Ingestion", context)
        self.assertEqual(plan_ingest["context"]["action"], "ingestion")
        
        exec_ingest = await self.agent.execute(plan_ingest)
        self.assertEqual(exec_ingest["status"], "success")
        self.assertGreater(exec_ingest["result"]["inserted_records"], 0)

        # Test forecast step
        plan_forecast = await self.agent.plan("Forecast SCOM metrics for pilot-srv-01", context)
        self.assertEqual(plan_forecast["context"]["action"], "forecast")
        
        # Backfill history so forecasting has enough data points
        SCOMDataSimulator.backfill_history(self.agent.db_manager, days=2, interval_sec=300)
        
        self.agent.predictor = SCOMChronosPredictor(force_mock=True)
        exec_forecast = await self.agent.execute(plan_forecast)
        self.assertEqual(exec_forecast["status"], "success")
        self.assertEqual(exec_forecast["result"]["server_name"], "pilot-srv-01.prod.local")

        # Test summarize
        summary = await self.agent.summarize(exec_forecast)
        self.assertIn("SCOM Diagnostic Report", summary)
        self.assertIn("pilot-srv-01", summary)


if __name__ == "__main__":
    import asyncio
    asyncio.run(unittest.main())
