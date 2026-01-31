import cv2
import numpy as np
import torch


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def preprocess_frame(frame_bgr, size):
    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
    frame = frame.astype(np.float32) / 255.0
    frame = (frame - np.array(CLIP_MEAN)) / np.array(CLIP_STD)
    frame = torch.from_numpy(frame).permute(2, 0, 1)
    return frame
