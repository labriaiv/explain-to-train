import numpy as np
import torch, cv2
import torch.nn as nn
from rollout import DividedAttentionRollout
from load_dataset import load_dataset
from utils_vid.accuracy import AverageMeter, calculate_accuracy
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support as score
from config import load_config
args = load_config()

class ET:

    def __init__(self, threshold, model, device, optimizer=None, criterion=None) -> None:
        self.threshold = threshold
        self.model = model
        self.device = device
        
        self.rollout = DividedAttentionRollout(model)
        self.train_loader, self.val_loader, self.test_loader = load_dataset()

        self.optimizer = optimizer if optimizer else torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=args.momentum)
        self.criterion = criterion if criterion else nn.CrossEntropyLoss()

    def crop_image(self, input_image, attribution_map):
        '''
        Function to crop the image based on the importance map; The main ET function
        '''
        cropped_image = torch.zeros(input_image.size())
        attribution_threshold = np.mean(attribution_map) + self.threshold*np.std(attribution_map)
        thresholded_map = np.uint8((attribution_map > attribution_threshold)*1)
        contours, _ = cv2.findContours(thresholded_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) 
        contour_interest = max(contours, key = cv2.contourArea)
        x,y,w,h = cv2.boundingRect(contour_interest)
        cropped_image[:,y:y+h, x:x+w] = input_image[:,y:y+h, x:x+w]
        return cropped_image

    def train(self):
        '''
        Training loop. The arguments are taken from config
        '''
        for epoch in range(args.epochs):
            train_loss = 0.0
            val_loss = 0.0
            validation_accuracies = AverageMeter()

            self.model.train()
            train_accuracies = AverageMeter()
            confusion_pred = []
            confusion_act = []
            self.optimizer.zero_grad()
            for idx, (data, labels) in enumerate(self.train_loader):
                data, labels = data.to(self.device), labels.to(self.device)
                for data_img in data:
                    data_img = torch.unsqueeze(data_img, dim=0).to(self.device)
                    masks = self.rollout(data_img).detach().cpu().numpy()
                    for index, mask in enumerate(masks):
                        mask= cv2.resize(mask, (data_img.shape[-2], data_img.shape[-1]))
                        mask = (mask- np.min(mask))/ (np.max(mask)-np.min(mask))
                        data_img[0,:,index,...] = self.crop_image(data_img[0,:,index,...], mask)
                # Forward pass
                try:
                    outputs = self.model(data)
                except Exception as e:
                    print(e)
                    print(data.shape)
                loss = self.criterion(outputs, labels)
                train_acc = calculate_accuracy(outputs, labels)
                _, predicted = torch.max(outputs, 1)
                confusion_pred += predicted.tolist()
                confusion_act += labels.tolist()
                # Backward and optimize
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                outputs = outputs.argmax(dim=1)

                train_loss += loss.item()
                train_accuracies.update(train_acc, data.size(0))
            checkpoint = {
                'epoch': epoch + 1,
                'val_loss_min': val_loss,
                'state_dict': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict(),
            }
            # save the checkpoint while training.
            self.save_checkpoint(checkpoint, epoch)

            # Validation part of the code
            confusion_pred = []
            confusion_act = []
            with torch.no_grad():
                self.model.eval()
                for _, (data, labels) in enumerate(self.val_loader):
                    data, labels = data.to(self.device), labels.to(self.device)
                    for k, data_img in enumerate(data):
                        data_img = torch.unsqueeze(data_img, dim=0).to(self.device)
                        masks = self.rollout(data_img).detach().cpu().numpy()
                        for index, mask in enumerate(masks):
                            mask = cv2.resize(mask, (data_img.shape[-2], data_img.shape[-1]))
                            mask = (mask- np.min(mask))/ (np.max(mask)-np.min(mask))
                            data_img[0,:,index,...] = self.crop_image(data_img[0,:,index,...], mask)
                    outputs = self.model(data)
                    loss = self.criterion(outputs, labels)
                    _, predicted = torch.max(outputs, 1)
                    confusion_pred += predicted.tolist()
                    confusion_act += labels.tolist()
                    val_acc = calculate_accuracy(outputs, labels)
                    val_loss += loss.item()
                    validation_accuracies.update(val_acc, data.size(0))
            train_loss = train_loss / len(self.train_loader)
            val_loss = val_loss / len(self.val_loader)

            print('Epoch: {} \tTraining Loss: {:.6f} \tValidation Loss: {:.6f} \tTrain Accuracy: {:.6f} \tValidation Accuracy: {:.6f} \tTrain BAcc: {:.6f} \tValidation BAcc: {:.6f}'.format(
                epoch + 1,
                train_loss,
                val_loss,
                train_accuracies.avg,
                validation_accuracies.avg
            ))
        return
    
    def save_checkpoint(self,state, epoch):
        f_path = args.runs_path/'ckpt_avg_pool_{}.pt'.format(epoch)
        torch.save(state, f_path)

    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.rollout = DividedAttentionRollout(self.model)
        print("Completed Loading the checkpoint ")
        return

    def test(self):
        '''
        Test loop.
        '''
        print("Running the test ")
        confusion_pred = []
        confusion_act = []
        test_accuracies = AverageMeter()
        self.model.eval()
        with torch.no_grad():
            correct = 0
            total = 0
            for _, (data, labels) in enumerate(self.test_loader):
                data, labels = data.to(self.device), labels.to(self.device)
                if data.shape[0]>16:
                    perm = torch.randperm(data.size(0))
                    indexes = perm[:16]
                    data = data[indexes]
                    labels = labels[indexes]
                for data_img in data:
                    data_img = torch.unsqueeze(data_img, dim=0).to(self.device)
                    masks = self.rollout(data_img).detach().cpu().numpy()
                    for index, mask in enumerate(masks):
                        mask= cv2.resize(mask, (data_img.shape[-2], data_img.shape[-1]))
                        mask = (mask- np.min(mask))/ (np.max(mask)-np.min(mask))
                        data_img[0,:,index,...] = self.crop_image(data_img[0,:,index,...], mask)
                outputs = self.model(data)
                _, predicted = torch.max(outputs, 1)
                confusion_pred += predicted.tolist()
                confusion_act += labels.tolist()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                test_acc = calculate_accuracy(outputs, labels)
                test_accuracies.update(test_acc, data.size(0))
        confusion_mat = confusion_matrix(y_true=confusion_act, y_pred=confusion_pred)
        pre, rec, fscore, _ = score(y_true=confusion_act, y_pred=confusion_pred)
        print('test acc: {:.2f}%'.format(float(correct) * 100 / total))
        print('confusion_matrix \n', confusion_mat)
        print('fscores\n', fscore, pre, rec)