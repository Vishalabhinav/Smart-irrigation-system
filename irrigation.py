# irrigation.py

import random
from datetime import datetime
import pandas as pd

class IrrigationSystem:
    def __init__(self, threshold=400):
        self.threshold = threshold
        self.moisture_history = []
        self.pump_status = False
        self.override = False  # Manual override flag

    def simulate_moisture(self):
        # Simulate a sensor value between 200 (dry) and 800 (wet)
        return random.randint(200, 800)

    def check_and_update(self, moisture):
        # Auto control logic
        if not self.override:
            self.pump_status = moisture < self.threshold

        # Log moisture
        self.moisture_history.append((datetime.now(), moisture, self.pump_status))
        return self.pump_status

    def get_history(self):
        return self.moisture_history[-20:]  # Last 20 records

    def set_threshold(self, value):
        self.threshold = value

    def set_override(self, status):
        self.override = status

    def get_dataframe(self):
        """
        Converts moisture history to a pandas DataFrame for ML model training.
        """
        data = self.moisture_history[-50:]  # Last 50 readings
        df = pd.DataFrame(data, columns=["Timestamp", "Moisture", "Pump ON"])
        df["Pump ON"] = df["Pump ON"].astype(int)
        return df
