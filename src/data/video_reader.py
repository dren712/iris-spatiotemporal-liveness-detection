"""Sequential decoding avoids unreliable codec seek positions and frame counts."""
from pathlib import Path
import hashlib
import math
import cv2
from .frame_sampler import uniform_indices

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v', '.webm', '.mpeg', '.mpg', '.mts', '.m2ts', '.3gp'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inspect_video(path):
    cap = cv2.VideoCapture(str(path))
    def prop(key):
        value = cap.get(key)
        return value if math.isfinite(value) and value >= 0 else 0
    opened = cap.isOpened()
    fps = prop(cv2.CAP_PROP_FPS)
    advertised = int(prop(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(prop(cv2.CAP_PROP_FRAME_WIDTH)), int(prop(cv2.CAP_PROP_FRAME_HEIGHT))
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or not frame.size:
                break
            count += 1
    finally:
        cap.release()
    # OpenCV cannot distinguish a clean EOF from every possible decoder error.
    issue = ('cannot_open' if not opened else 'no_readable_frames' if not count else
             'decoded_count_mismatch' if advertised > 0 and advertised != count else '')
    return dict(video_path=str(Path(path).resolve()), filename=Path(path).name,
                extension=Path(path).suffix.lower(), duration=count / fps if fps else '',
                fps=fps, width=width, height=height, total_frames=advertised,
                readable_frames=count, readable=bool(count), issue=issue, sha256=sha256(path))


def read_sequence(path, sequence_length=16, transform=None):
    """Two passes, bounded memory: count readable frames, then keep chosen frames.

    A short nonempty stream repeats frames. An empty/unreadable stream raises an
    informative error instead of silently substituting data from another video.
    """
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                break
            count += 1
    finally:
        cap.release()
    if not count:
        raise ValueError(f'No readable frames: {path}')
    indices = uniform_indices(count, sequence_length)
    selected = {}
    targets = set(indices.tolist())
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(count):
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                raise ValueError(f'Video changed or decoding failed on second pass: {path}, frame {i}')
            if i in targets:
                selected[i] = transform(frame) if transform else frame
    finally:
        cap.release()
    return [selected[int(i)] for i in indices]
