from utils_vid.video_dataset import VideoDataset, collate
from torch.utils.data import  DataLoader
import os
from utils_vid.imbalanced import ImbalancedDatasetSampler
from config import load_config
args = load_config()


def load_dataset():
    '''
    Function to load the UCF50 dataset. To change the folder check the config.py 
    script: args.dataset_root. The train val and test files are to be given as csv
    and are provided with the code.
    '''
    train_set = VideoDataset(annotation_file = os.path.join(*[args.root_dir, 'data','train_set.csv']),
        width=args.width, height=args.height,
        window_length=args.window_length, temporal_shift=args.temporal_shift)

    val_set = VideoDataset(annotation_file = os.path.join(*[args.root_dir, 'data','val_set.csv']),
            width=args.width, height=args.height,
            window_length=args.window_length, temporal_shift=args.temporal_shift)

    test_set = VideoDataset(annotation_file = os.path.join(*[args.root_dir, 'data','test_set.csv']),
            width=args.width, height=args.height,
            window_length=args.window_length, temporal_shift=args.temporal_shift)
    
    train_sampler = ImbalancedDatasetSampler(train_set)
    val_sampler = ImbalancedDatasetSampler(val_set)
    test_sampler = ImbalancedDatasetSampler(test_set)

    train_loader = DataLoader(train_set,
                    sampler=train_sampler,
                    batch_size=args.batch_size,
                    collate_fn=collate,
                    num_workers=args.num_workers)

    val_loader = DataLoader(val_set,  sampler=val_sampler,
                                batch_size=args.batch_size,
                                collate_fn=collate,
                                num_workers=args.num_workers)
    test_loader = DataLoader(test_set,sampler=test_sampler,
                                batch_size=args.batch_size,
                                collate_fn=collate,
                                num_workers=args.num_workers)

    return train_loader, val_loader, test_loader
