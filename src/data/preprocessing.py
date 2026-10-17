import cv2
import numpy as np
import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class FramePreprocessor:
    """Optional ROI callable receives RGB and must return a nonempty RGB crop."""
    def __init__(self, image_size=224, mode='whole', center_crop_fraction=1.0, roi=None):
        if image_size < 1 or mode not in ('whole', 'center') or not 0 < center_crop_fraction <= 1:
            raise ValueError('Invalid preprocessing settings')
        self.image_size, self.mode = image_size, mode
        self.fraction, self.roi = center_crop_fraction, roi

    def __call__(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.roi is not None:
            rgb = self.roi(rgb)
            if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
                raise ValueError('ROI must return a nonempty RGB image')
        elif self.mode == 'center':
            h, w = rgb.shape[:2]
            side = max(1, int(min(h, w) * self.fraction))
            y, x = (h - side) // 2, (w - side) // 2
            rgb = rgb[y:y + side, x:x + side]
        rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255
        return (tensor - tensor.new_tensor(MEAN)[:, None, None]) / tensor.new_tensor(STD)[:, None, None]
