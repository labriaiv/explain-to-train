import cv2
import torch
from torch.utils.data import Dataset
from pathlib import Path
import pandas as pd
import os
from config import load_config
args = load_config()

class createDataset(Dataset):

    def __init__(
        self,
        split='train',
        min_frames=8,
        root_dir=None
    ):
        """
        Args:
            root_dir (string): Directory with all the videos. Each class must be in a different folder
            channels: Number of channels of frames
            width, height: Dimensions of the frames
            min_frames: parameter to ignore videos with fewer frames than min_frames

            This class is to save the train, val and test video names in appropriate csv files. It also 
            checks if the videos in the dataset are well formatted and have the requried min frames. Else
            these videos are excluded from the dataset

            The code has been adapted from : https://github.com/temur-kh/video-classification-cv/tree/master for the 
            train, val and test splits
        """
        self.root_dir = root_dir if root_dir else args.root_dir
        self.min_frames = min_frames

        self.classes_file = os.path.join(*[self.root_dir, 'data', 'classInd.txt'])
        self.videos_dir = args.video_dir
        if split in ('train', 'val'):
            labels_file = os.path.join(*[self.root_dir, 'data', 'trainlist.txt'])
        else:
            labels_file = os.path.join(*[self.root_dir, 'data', 'testlist.txt'])

        self.videos = []
        self.video_names = []
        self.labels = []
        self.classes = {}
        self.split = split

        with open(self.classes_file, 'rt') as fp:
            for line in fp:
                ind, label = line.split()
                self.classes[label] = int(ind) - 1

        with open(labels_file, "rt") as fp:
            for line in fp:
                file_path = None
                if split in ('train', 'val'):
                    path, ind = line.split()
                    path = path.split('/')[1]
                    file_path = os.path.join(*[self.root_dir, 'UCF50', path])
                    if (split == 'val' and 'g24' in path or 'g25' in path) or (
                            split == 'train' and not ('g24' in path or 'g25' in path)):
                        self.labels.append(int(ind) - 1)
                    else:
                        continue
                elif split == 'test':
                    clas, path = line.split('/')
                    file_path =os.path.join(*[self.root_dir, 'UCF50', path.strip()])
                    label = self.classes[clas]
                    self.labels.append(label)

                file_path = file_path.strip()
                self.video_names.append(file_path)
         
    def test_frames(self, video_name):
        '''
        Function checks if the videos in the dataset have the minimum number of frames and if the formatting is good.
        Else drops the video from the dataset
        '''
        try:
            cap = cv2.VideoCapture(Path(video_name).as_posix())
            num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert self.min_frames <= num_frames, AssertionError(f'Video {video_name}, minimum frames condition unsatisfied')
            for f in range(num_frames):
                success, _ = cap.read()
                if success:
                    continue
                else:
                    raise AssertionError(f'Could Not read all the frames in the video {video_name}')
        except AssertionError as e:
             return -1, video_name
        except Exception as e:
             return -1, video_name
        return 1, video_name
    

    def __len__(self):
        return len(self.labels)



def get_dataset():
    train_set = createDataset(split='train')
    val_set = createDataset(split='val')
    test_set = createDataset(split='test')

    train_set_size = len(train_set)
    val_set_size = len(val_set)
    test_set_size = len(val_set)
    print("Train Size: ", train_set_size, " Val Size : ", val_set_size, " Test Size: ", test_set_size)

    df_val = pd.DataFrame({'VIDEO_PATH':val_set.video_names, 'LABELS':val_set.labels})

    for idx in range(val_set_size):
        flag, slices = val_set.test_frames(val_set.video_names[idx])
        if flag == -1:
            df_val = df_val.drop(df_val[df_val['VIDEO_PATH'] == val_set.video_names[idx]].index)
    df_val.to_csv(os.path.join(*[args.root_dir, 'data','val_set.csv']), index=False)
    print('VAL Completed', len(df_val))

    test_set_size = len(test_set)
    df_test = pd.DataFrame({'VIDEO_PATH':test_set.video_names, 'LABELS':test_set.labels})

    for idx in range(test_set_size):
        flag, slices = test_set.test_frames(test_set.video_names[idx])
        if flag == -1:
            df_test = df_test.drop(df_test[df_test['VIDEO_PATH'] == test_set.video_names[idx]].index)
    df_test.to_csv(os.path.join(*[args.root_dir, 'data','test_set.csv']), index=False)
    print('TEST Completed', len(df_test))

    train_set_size = len(train_set)
    df_train = pd.DataFrame({'VIDEO_PATH':train_set.video_names, 'LABELS':train_set.labels})

    for idx in range(train_set_size):
        flag, slices = train_set.test_frames(train_set.video_names[idx])
        if flag == -1:
            df_train = df_train.drop(df_train[df_train['VIDEO_PATH'] == train_set.video_names[idx]].index)
    df_train.to_csv(os.path.join(*[args.root_dir, 'data','train_set.csv']), index=False)
    print('TRAIN Completed', len(df_train))

    return

if __name__ == '__main__':
    get_dataset()