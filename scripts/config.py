import argparse


def load_config():
    parser = argparse.ArgumentParser()

    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--cuda', type=bool, default=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--print_intervals', type=int, default=10)  
    parser.add_argument('--evaluation', type=bool, default=False)


    parser.add_argument('--height', type=int, default=224)
    parser.add_argument('--width', type=int, default=224)
    parser.add_argument('--window_length', type=int, default=8)
    parser.add_argument('--temporal_shift', type=int, default=30)

    parser.add_argument('--num_classes', type=int, default=50) # Update based on the number of classes 
    parser.add_argument('--threshold', type=int, default=-0.5) # Update for cropping of input frames with ET
    parser.add_argument('--root_dir', default='./explain-to-train') #Add the correct root path
    parser.add_argument('--run_mode', type=str, default='test') # Use train for training

    return parser.parse_args()
