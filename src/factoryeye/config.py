"""Run settings. Each demo clip has its own counting line in configs/lines.yaml."""
from dataclasses import dataclass, field, fields

import yaml


@dataclass
class Settings:
    detector: str = "weights/bottle_yolo11n.pt"
    inspector: str = "weights/quality_yolo11s-cls.pt"
    imgsz: int = 640
    conf: float = 0.20
    iou: float = 0.6
    stride: int = 1                  # run the detector on every n-th frame
    line: list = field(default_factory=lambda: [0.5, 0.0, 0.5, 1.0])   # x1 y1 x2 y2, fractions of the frame
    direction: int = 0               # +1 / -1 to count one way only, 0 both
    min_hits: int = 2
    stop_after: float = 4.0          # seconds without a bottle -> line stop alert
    inspect: bool = True             # set false on lines where bottles are still open/empty by design
    reject_conf: float = 0.75
    min_inspect_px: int = 200        # bottles shorter than this in the frame are counted but not judged
    min_votes: int = 3
    tracker: str = "bytetrack_fastline.yaml"
    roi: list = None                 # x1 y1 x2 y2 fractions: the detector only looks at this region
    classes: list = None             # detector class ids to keep (None = all)
    title: str = "Bottle line"
    source: str = ""                 # credit shown in the dashboard footer

    @classmethod
    def load(cls, path=None, clip=None, **over):
        s = cls()
        if path:
            data = yaml.safe_load(open(path)) or {}
            merged = dict(data.get("defaults", {}))
            if clip and clip in data.get("clips", {}):
                merged.update(data["clips"][clip])
            for k, v in merged.items():
                if k in {f.name for f in fields(cls)}:
                    setattr(s, k, v)
        for k, v in over.items():
            if v is not None:
                setattr(s, k, v)
        return s
