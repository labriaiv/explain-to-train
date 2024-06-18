import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import pandas as pd
import os
from config import load_config
args = load_config()

def resize_crop(frame, output_shape):
    # Rescale image with fixed aspect ratio
    # and center crop
    im_h, im_w, _ = frame.shape
    out_w, out_h = output_shape

    scale = max(out_h / im_h, out_w / im_w)

    # scale the image
    new_w, new_h = int(im_w * scale), int(im_h * scale)
    frame = cv2.resize(frame, (new_w, new_h))

    # center crop the image
    min_size = min(new_w, new_h)
    offset_w = int((new_w - min_size) / 2)
    offset_h = int((new_h - min_size) / 2)

    return frame[offset_h:offset_h+out_h, offset_w:offset_w+out_w]


class VideoReader():
    def __init__(self, min_frames=8, channels=3, width=1280, height=720):
        self.min_frames = min_frames
        self.channels = channels
        self.width = width
        self.height = height

    def _read_video(self, video_name):
        # Open the video file
        cap = cv2.VideoCapture(Path(video_name).as_posix())
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert self.min_frames <= num_frames, AssertionError(f'Video {video_name}, minimum frames condition unsatisfied')

        frames = torch.FloatTensor(num_frames, self.channels, self.height, self.width)
        for f in range(num_frames):
            success, frame = cap.read()
            if success:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = resize_crop(frame, (self.width, self.height))
                frame = torch.from_numpy(frame)
                frame = frame.permute(2, 0, 1) # HWC2CHW
                frames[f, :, :, :] = frame
            else:
                raise AssertionError(f'Could Not read all the frames in the video {video_name}')
        if num_frames > 16*8:
            max = 16*8
            skip_ = int(np.ceil(num_frames/max))
            frames = frames[::skip_,:,:,:]
        return frames / 255.0 #TODO Add correct transforms

    def generate_slices(self, video_name, window_length=8, temporal_shift=4):
        # reading the video
        try:
            video = self._read_video(video_name)
        except AssertionError as e:
            print(e)
            return None
        except Exception as e:
            print(f'Unexpected error while reading video {video_name}: ', e)
            return None

        num_frames = len(video)
        slices = [video[i:i+window_length] for i in range(0, num_frames, temporal_shift) if (i+window_length) <= num_frames]
        return torch.stack(slices, axis=0).permute(0, 2, 1, 3, 4)

class VideoDataset(Dataset):
    """Dataset Class for Loading Video"""

    def __init__(
        self,
        annotation_file,
        channels=3,
        width=1280,
        height=720,
        window_length=8,
        temporal_shift=4,
        min_frames=8,
        root_dir=None,
    ):
        """
        Args:
            root_dir (string): Directory with all the videos. Each class must be in a different folder
            channels: Number of channels of frames
            width, height: Dimensions of the frames
            window_length: Number of frames to be loaded in a video slice
            temporal_shift: step size when generating video slices
            min_frames: parameter to ignore videos with fewer frames than min_frames
        """

        self.root_dir = root_dir if root_dir else args.root_dir
        self.annotation_file = annotation_file
        self.channels = channels
        self.width = width
        self.height = height
        self.window_length = window_length
        self.temporal_shift = temporal_shift
        self.min_frames = min_frames

        self.df = pd.read_csv(os.path.join(annotation_file), sep=',')
        self.video_reader = VideoReader(min_frames, channels, width, height)
        print(len(self.df['VIDEO_PATH']))

    def _get_label(self, idx):
        class_name = self.df['LABELS'][idx]
        return class_name

    def __len__(self):
        return len(self.df['VIDEO_PATH'])

    def __getitem__(self, idx):
        '''
        Returns maximum number of video windows and labels at the index idx
        '''
        video_name = os.path.join(self.root_dir,self.df['VIDEO_PATH'][idx])
        label = self._get_label(idx)
        slices = self.video_reader.generate_slices(video_name, self.window_length, self.temporal_shift)
        if slices != None: return slices, [label]*len(slices)

def collate(batch):
    """
    This function is necessary to correctly concatenate batches when using a data loader
    convert batch = [[window1, window2, window3], [window1, window2], [window1, window2, window3]]
    and labels = [[label, label, label], [label, label], [label, label, label]]
    to => [window1, window2, window3, window1, window2, window1, window2, window3]
        => [label, label, label, label, label, label, label, label]
    """ 
    ret_slices, ret_labels = [], []        
    for slc, lbl in filter(None, batch):
        ret_slices += slc
        ret_labels += lbl
    return (torch.stack(ret_slices, axis=0), torch.LongTensor(ret_labels)) if len(ret_labels) > 0 else None
