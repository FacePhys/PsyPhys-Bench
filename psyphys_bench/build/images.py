"""Model-input images of the emotion, gaze and eye-state items, rebuilt from the dataset's own files.

What the evaluation sent for these tasks (benchmark package rendering, then the main setting's prebuilt frames):
  emotion   16 frames evenly spaced over the clip (np.linspace over all decoded frames, rounded), timestamps k / fps
  gaze/eye  one image: the dataset's image, or its face view (RT-BENE), or a normalized face (MPIIFaceGaze,
            ColumbiaGaze: a perspective warp to a virtual camera, 224x224, saved once as JPEG quality 95)
Every image is then downscaled to a long side of at most 448 px (INTER_AREA) and saved as JPEG quality 95; those
JPEG bytes are the model input. Functions take the raw bytes of the source file and return [(time_s, jpeg_bytes)].
"""
import tempfile

import cv2
import numpy as np

EMOTION_FRAMES, MAX_SIDE, QUALITY = 16, 448, 95
ROI_NORM = 224


def _jpeg(image):
    ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return buf.tobytes()


def _input_jpeg(image):
    h, w = image.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        image = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return _jpeg(image)


def decode(data, flags=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    if image is None:
        raise ValueError('undecodable image')
    return image


def emotion_clip(data, suffix):
    """16 evenly spaced frames of a video file given as bytes (suffix: the file's extension, for the demuxer)."""
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(data)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
    if not frames:
        raise ValueError('no decodable frames')
    picks = np.unique(np.linspace(0, len(frames) - 1, min(EMOTION_FRAMES, len(frames))).round().astype(int))
    return [(round(k / fps, 3), _input_jpeg(frames[k])) for k in picks]


def still(data):
    """One image file as the model input."""
    return [(0.0, _input_jpeg(decode(data)))]


def normalized(data, warp, flags=cv2.IMREAD_COLOR, flip=False):
    """A face normalized by a 3x3 perspective warp (from the item's `warp`), stored once as JPEG, then the input.
    ColumbiaGaze decodes its 5184x3456 photos at 1/4 size (flags = cv2.IMREAD_REDUCED_COLOR_4) before warping;
    MPIIFaceGaze right-eye entries are the normalized face flipped left-right."""
    face = cv2.warpPerspective(decode(data, flags), np.asarray(warp, float), (ROI_NORM, ROI_NORM))
    if flip:
        face = cv2.flip(face, 1)
    return [(0.0, _input_jpeg(decode(_jpeg(face))))]
