"""Model-input frames of a video item (physiology and state tiers), rebuilt from the dataset's own files.

An index item gives the source frames to read (`frames`: [time_s, source_frame_index]) and the crop pipeline the
benchmark used (`roi`):
  1. the frame, made upright with `rotation_k` numpy rot90 turns;
  2. the stored crop `stored_crop_xyxy` (source pixels), downscaled to `stored_size` with INTER_AREA when
     `stored_scale` < 1;
  3. the ROI `roi_xyxy_in_stored` (integer slice of step 2), resized to `out_size` with INTER_AREA when shrinking
     and INTER_CUBIC otherwise.
The result is what the evaluation sent as lossless PNG. Readers return RGB uint8.
"""
import glob
import os

import cv2
import numpy as np


class Source:
    """Random access by frame index to a video file, a directory of PNG frames (PURE) or an MMPD .mat."""

    def __init__(self, path, rotation_k=0, float_to_uint8='round'):
        self.k, self.to_uint8 = rotation_k, float_to_uint8
        if os.path.isdir(path):
            self.kind, self.files = 'png', sorted(glob.glob(os.path.join(path, '*.png')))
        elif path.endswith('.mat'):
            import scipy.io
            self.kind, self.v = 'mat', scipy.io.loadmat(path, variable_names=['video'])['video']
        else:
            self.kind, self.path, self.cap, self.pos = 'video', path, cv2.VideoCapture(path), 0
            if not self.cap.isOpened():
                raise OSError(f'cannot open {path}')

    def frame(self, k):
        if self.kind == 'video':
            if k < self.pos:                         # rewind by reopening, then read forward: frame-number seeks
                self.cap.release()                   # land on the wrong frame in some containers
                self.cap, self.pos = cv2.VideoCapture(self.path), 0
            while self.pos < k:
                if not self.cap.grab():
                    raise IndexError(f'frame {k} beyond the end')
                self.pos += 1
            ok, bgr = self.cap.read()
            if not ok:
                raise IndexError(f'cannot read frame {k}')
            self.pos += 1
            im = bgr[..., ::-1]
        elif self.kind == 'png':
            im = cv2.imread(self.files[k])[..., ::-1]
        else:
            x = np.asarray(self.v[k])
            if x.max() <= 1.5:                       # MMPD: floats in [0, 1]
                x = (x * 255).round().clip(0, 255) if self.to_uint8 == 'round' else np.clip(x, 0, 1) * 255
            im = np.asarray(x).clip(0, 255).astype(np.uint8)
        return np.ascontiguousarray(np.rot90(im, self.k)) if self.k else np.ascontiguousarray(im)


def stored_crop(im, roi):
    x1, y1, x2, y2 = roi['stored_crop_xyxy']
    c = im[y1:y2, x1:x2]
    if roi['stored_scale'] < 1:
        c = cv2.resize(c, tuple(roi['stored_size']), interpolation=cv2.INTER_AREA)
    return c


def model_input(stored, roi):
    x1, y1, x2, y2 = roi['roi_xyxy_in_stored']
    crop = stored[y1:y2, x1:x2]
    size = tuple(roi['out_size'])
    return cv2.resize(crop, size, interpolation=cv2.INTER_AREA if size[0] <= crop.shape[1] else cv2.INTER_CUBIC)


_open = {}


def render(item, path):
    """[(time_s, RGB frame)] of one item; path is the item's source resolved under the user's dataset root.
    The last opened source is kept, so items of one recording processed in frame order decode it once."""
    roi = item['roi']
    key = (path, roi.get('rotation_k', 0), roi.get('float_to_uint8', 'round'))
    if key not in _open:
        _open.clear()
        _open[key] = Source(*key)
    src = _open[key]
    return [(t, model_input(stored_crop(src.frame(k), roi), roi)) for t, k in item['frames']]
