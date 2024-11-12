# ET: Explain To Train: Leveraging Explanation to Ehance the Training of a Multimodal Transformer
<p align="center">
  <img src="images/video_training.png?ref_type=heads" alt="ET for videos" width="100%" />  
   <br>
  <em>Figure 1: The ET framwork to extract the attention weights from a Video transformer using FEM explanation method for each input frame and use it to select the salient region of eacg frame for training the model.</em>
</p>

### Description
This is an official GitHub repository for the PyTorch implementation of ET: EXPLAIN TO TRAIN from our paper ["ET: EXPLAIN TO TRAIN: LEVERAGING EXPLANATIONS TO ENHANCE THE TRAINING OF A MULTIMODAL TRANSFORMER", ICIP, 2024](https://ieeexplore.ieee.org/document/10647286). 

Our work is a novel framework to use explanations for the training of a DNN model by guiding the network to focus only on the salient regions of the input during training epochs. 

<p align="center">
  <img src="images/multimodal_training.png?ref_type=heads" alt="ET for videos" width="80%" />  
   <br>
  <em>Figure 1: ET for a) Video branch b) Signal branch to retain salient input regions for the Multimodal transformer trained using a late fusion strategy and a combined loss for the two branches</em>
</p>

### Installation
Install the following packages:
- torch, torchvision: `pip install torch torchvision`
- pandas: `pip install pandas`
- einops: `pip install einops`
- scikit-learn: `pip install scikit-learn`
- OpenCV: `pip install opencv-python`

You can install them individually or you can run the following code instead:
```
pip install -r requirements.txt
```

### 1. Download the UCF50 dataset

You may directly download the dataset from the original website and decompress it in the root directory of the project with the following code:
```
wget --no-check-certificate "https://www.crcv.ucf.edu/data/UCF50.rar"
unrar e UCF50.rar UCF50

```
[UCF50](https://www.crcv.ucf.edu/data/UCF50.php) has total 6676 videos from 50 actions. Videos have various time lengths (frames) and different 2d image size; the shortest is 28 frames. 

> 📝 **_NOTE:_** Set the `root_dir` in the `scripts/config.py` script to your current dir before you run any of the other scripts

### 2. Create the train, test and validation split

Run the following script to create the corresponding `csv` files in the `data` folder. 
```
python scripts/create_dataset.py
```

### 3. Download pretrained model

All the video transformers have an input resolution of 8×224 × 224 and are pre-trained on the Kinetics-600 dataset before fine-tuning. 
To dowload the pre-trained weights use the following command
```
wget https://www.dropbox.com/s/4h2qt41m2z3aqrb/TimeSformer_divST_8x32_224_K600.pyth -O pretrained/TimeSformer_divST_8x32_224_K600.pyth
```


### 4. Inference

To run the inference you will have to change the `run_mode` argument in the `config` file. It is set to `test` by default which makes the code run in the inference mode. 

Currently we provide the weights for the trained model for the **UCF50** dataset only. The BIRDS dataset is under the process of privacy compliance before it can be released and hence the code or the weights for the same are not availble currently. 

The weights are in the `runs` folder and to get run the inference use the following command:

```
python scripts/main.py
```

### 5. Training

Change the `run_mode` argument in the `config` file to `train`. The parameters used during training as reported in our work are the values set for the arguments. You can change the arguments like `epochs`, `lr`, `momentum` etc. to achieve desired results.

For training you can execute the `main.py` once again.

### Citation

If you use this paper, please cite it as follows:

```BibTex
@inproceedings{ayyar2024explain,
  title={ET: Explain to Train: Leveraging Explanations to Enhance the Training of A Multimodal Transformer},
  author={Ayyar, Meghna P and Benois-Pineau, Jenny and Zemmari, Akka},
  booktitle={2024 IEEE International Conference on Image Processing (ICIP)},
  pages={235--241},
  year={2024},
  organization={IEEE}
}
```
# Acknowledgements

The current repo uses the [TimeSformer](https://github.com/facebookresearch/TimeSformer/tree/main) model from Facebook research.
For the UCF50 data the following sources have been used
- Dataset: [UCF50](https://www.crcv.ucf.edu/data/UCF50.php)
- Labels: [Github repo](https://github.com/temur-kh/video-classification-cv/tree/master)
