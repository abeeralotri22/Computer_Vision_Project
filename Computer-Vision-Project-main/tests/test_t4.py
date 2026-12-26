import cv2
import numpy as np
from synth import Camera, feed, locked, new_pipeline


def printed_corners(camera, pipeline):
    return cv2.perspectiveTransform(pipeline.grid.corners[None], np.linalg.inv(camera.M))[0]


def test_reaches_track_and_finds_words():
    pipeline = locked(Camera())
    assert pipeline.state == "TRACK" and sum(m.found for m in pipeline.results) >= 7

def test_full_detection_at_most_20_percent_when_static():
    camera = Camera()
    pipeline = locked(camera)
    before = pipeline.detections
    for _ in range(100):
        feed(pipeline, camera.frame())
    assert pipeline.detections - before <= 20


def test_tracking_stays_on_the_sheet_while_moving_and_tilting():
    camera = Camera()
    pipeline = locked(camera)
    start = printed_corners(camera, pipeline)
    for i in range(120):
        feed(pipeline, camera.frame(tx=-i, angle=0.3 * i, tilt=0.3 * i))
        assert pipeline.state == "TRACK"
        truth = cv2.perspectiveTransform(start[None], camera.M)[0]
        assert np.linalg.norm(pipeline.grid.corners - truth, axis=1).max() < 8


def test_lost_then_search():
    camera = Camera()
    pipeline = locked(camera)
    empty = np.full((720, 1280, 3), 100, np.uint8)
    assert feed(pipeline, empty) == "LOST"
    for _ in range(60):
        feed(pipeline, empty)
    assert pipeline.state == "SEARCH"


def test_no_grid_stays_in_search():
    pipeline = new_pipeline()
    assert feed(pipeline, np.full((720, 1280, 3), 100, np.uint8)) == "SEARCH"
