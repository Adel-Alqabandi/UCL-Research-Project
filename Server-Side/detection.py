from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import cv2

from config import YOLO_WEIGHTS, AREA_MIN_RGB

@dataclass
class DetInst:
    cls: str
    conf: float
    xyxy: Tuple[int,int,int,int]
    mask: np.ndarray

class YOLOSegDetector:
    def __init__(self, weights: Optional[str] = None, device: Optional[str] = None, imgsz: int = 480):
        try:
            from ultralytics import YOLO
        except Exception as e:
            raise RuntimeError("Ultralytics YOLO not installed") from e
        self.model = YOLO(weights or YOLO_WEIGHTS)
        self.device = device
        self.imgsz = imgsz

    def infer(self, bgr: np.ndarray, conf_thres: float = 0.25) -> List[DetInst]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.model.predict(source=rgb, imgsz=self.imgsz, conf=conf_thres, verbose=False, device=self.device)
        out: List[DetInst] = []
        if not res:
            return out
        r0 = res[0]
        if r0.masks is None:
            return out
        H, W = bgr.shape[:2]
        names = self.model.names

        xyxy = r0.boxes.xyxy.cpu().numpy().astype(int)
        conf = r0.boxes.conf.cpu().numpy()
        clsid = r0.boxes.cls.cpu().numpy().astype(int)
        masks = r0.masks.data.cpu().numpy()
        for i in range(masks.shape[0]):
            m = (masks[i] > 0.5).astype(np.uint8)
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            x1,y1,x2,y2 = [int(v) for v in xyxy[i]]
            if (m.sum() < AREA_MIN_RGB) or x1>=x2 or y1>=y2:
                continue
            out.append(DetInst(cls=names[int(clsid[i])], conf=float(conf[i]), xyxy=(x1,y1,x2,y2), mask=m))
        return out
