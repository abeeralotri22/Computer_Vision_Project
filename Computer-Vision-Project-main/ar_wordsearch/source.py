from pathlib import Path

import cv2

from .io_utils import imread

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


class FrameSource:
    def __init__(self, source, width=1280, height=720):
        source = str(source)
        self._cap = None
        self._images = None
        self._index = 0

        if Path(source).is_dir():
            self.kind = "folder"
            self._images = sorted(p for p in Path(source).iterdir()
                                  if p.suffix.lower() in IMAGE_EXTS)
            if not self._images:
                raise ValueError(f"No images in folder: {source}")
            return

        self.kind = "camera" if source.isdigit() else "video"
        self._cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self._cap.isOpened():
            raise ValueError(f"Cannot open source: {source}")
        if self.kind == "camera":
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        if self._images is not None:
            while self._index < len(self._images):
                frame = imread(self._images[self._index])
                self._index += 1
                if frame is not None:
                    return frame
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def release(self):
        if self._cap is not None:
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
