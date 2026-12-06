from dataclasses import dataclass
from datetime import datetime
from typing import List

@dataclass
class LogEntry:
    stage: str
    event: str
    detail: str
    timestamp: str
    icon: str

class PipelineLogger:
    def __init__(self):
        self.logs: List[LogEntry] = []
    
    def log(self, stage: str, event: str, detail: str, icon: str = "🔹"):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        entry = LogEntry(stage=stage, event=event, detail=detail, timestamp=ts, icon=icon)
        self.logs.append(entry)
