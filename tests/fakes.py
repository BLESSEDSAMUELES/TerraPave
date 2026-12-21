"""Lightweight stand-ins for Ultralytics objects so unit tests never load real weights."""

import numpy as np


class _Tensor:
    def __init__(self, data):
        self._data = np.asarray(data, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._data


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = _Tensor(xyxy), _Tensor(conf), _Tensor(cls)

    def __len__(self):
        return len(self.conf.numpy())


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeYOLO:
    """Returns fixed boxes and records the frames it was called with."""

    def __init__(self, names, boxes=()):
        self.names = dict(enumerate(names))
        self._boxes = list(boxes)  # (x1, y1, x2, y2, conf, cls)
        self.calls = []

    def __call__(self, frame, conf=0.25, verbose=False):
        self.calls.append(frame)
        if not self._boxes:
            return [_Result(_Boxes(np.zeros((0, 4)), [], []))]
        arr = np.array(self._boxes, dtype=np.float32)
        return [_Result(_Boxes(arr[:, :4], arr[:, 4], arr[:, 5]))]
