import sys
sys.path.append('./')
import numpy as np
import torch, os
import random
from config import load_config
from baselines.timesformer.models.vit import TimeSformer
from et_video import ET
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ['CUDA_VISIBLE_DEVICES'] = "0"


def main(): 
    np.random.seed(6)
    random.seed(6)
    torch.manual_seed(6)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    
    args = load_config()
    model = TimeSformer(img_size=224, num_classes=args.num_classes, num_frames=8,\
     attention_type='divided_space_time', pretrained=True,pretrained_model=os.path.join(args.root_dir,'pretrained/TimeSformer_divST_8x32_224_K600.pyth'))
    model = model.to(device)

    # If you want to only run the test
    checkpoint_path = os.path.join(*[args.root_dir,'runs', 'trained_weights_UCF50.pt'])
    # To only test
    if args.run_mode == 'test':
        et_test = ET(threshold=args.threshold, model=model, device=device)
        et_test.load_checkpoint(checkpoint_path)
        et_test.test()
    else:
        # To train
        et_train = ET(threshold=args.threshold, model=model, device=device)
        et_train.train()

if __name__ == '__main__':
    main()