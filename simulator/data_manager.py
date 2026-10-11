"""
CICEV2023 Test-Split Data Manager
=================================
Playback and lookup over the 1,188 authentic test windows of the paper's
evaluation split (built by build_real_dataset.py).
"""

import pickle
from pathlib import Path

DATA_PACKAGE_PATH = Path(__file__).resolve().parent / "data" / "cicev_test_package.pkl"

FILTERS = ("ALL", "ATTACK_ONLY", "NORMAL_ONLY")


class CICEVDataManager:
    def __init__(self):
        if not DATA_PACKAGE_PATH.exists():
            raise FileNotFoundError(f"Data package not found at {DATA_PACKAGE_PATH}. Run build_real_dataset.py first.")
        with open(DATA_PACKAGE_PATH, "rb") as f:
            pkg = pickle.load(f)
        self.records = pkg["records"]
        self.bounds = pkg["bounds"]
        self.feature_names = pkg["feature_names"]
        self.feature_categories = pkg["feature_categories"]
        self.overall_stats = pkg["overall_stats"]
        self.model_config = pkg.get("model_config", {})
        self.stations = sorted({r["station_id"] for r in self.records}, key=lambda s: (s.startswith("GS"), s))
        self._by_id = {r["seq_id"]: i for i, r in enumerate(self.records)}
        self.active_filter = "ALL"
        self.filtered_indices = []
        self.position = -1
        self.apply_filter("ALL")
        print(f"[DataManager] Loaded {len(self.records)} CICEV2023 test windows from {len(self.stations)} nodes.")

    def apply_filter(self, name: str):
        if name == "ATTACK_ONLY":
            keep = lambda r: r["true_label"] == 1
        elif name == "NORMAL_ONLY":
            keep = lambda r: r["true_label"] == 0
        elif name in self.stations:
            keep = lambda r: r["station_id"] == name
        else:
            name, keep = "ALL", lambda r: True
        self.active_filter = name
        self.filtered_indices = [i for i, r in enumerate(self.records) if keep(r)]
        self.position = -1

    def next_index(self) -> int:
        self.position = (self.position + 1) % len(self.filtered_indices)
        return self.filtered_indices[self.position]

    def current_index(self) -> int:
        return self.filtered_indices[max(self.position, 0)]

    def index_of(self, seq_id: str):
        idx = self._by_id.get(seq_id)
        if idx is not None and idx in self.filtered_indices:
            self.position = self.filtered_indices.index(idx)
        return idx

    def progress(self) -> dict:
        return {"position": self.position + 1, "total": len(self.filtered_indices)}

    def summary_list(self) -> list:
        return [{"seq_id": r["seq_id"], "station_id": r["station_id"], "true_label": r["true_label"],
                 "mitigation": r["mitigation_action"]} for r in self.records]
