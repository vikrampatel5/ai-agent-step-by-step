"""Step 6 (part 1) - TRACES: record the whole run, not just the final answer."""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Trace:
    task: str
    events: list[dict] = field(default_factory=list)
    started: float = field(default_factory=time.time)

    def log(self, kind: str, **data) -> None:
        self.events.append({"t": round(time.time() - self.started, 3), "kind": kind, **data})

    @property
    def tool_calls(self) -> list[str]:
        return [e["tool"] for e in self.events if e["kind"] == "tool_call"]

    @property
    def steps(self) -> int:
        return sum(1 for e in self.events if e["kind"] == "llm_step")

    def save(self, folder: str | Path = "traces") -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"run-{time.strftime('%Y%m%d-%H%M%S')}-{int(self.started * 1000) % 1000:03d}.jsonl"
        with path.open("w") as f:
            f.write(json.dumps({"kind": "task", "task": self.task}) + "\n")
            for e in self.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        return path
