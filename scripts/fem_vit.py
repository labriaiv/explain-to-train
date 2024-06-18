import torch
class FEM():
    def __init__(self, device=None, sigma=None):
        self.device = device
        self.sigma = sigma

    def get_binary_map(self, attention_map): # This function genrates normalised normalized
        '''
        generates binary map of feature map by thresholding 
        input:  tensor 
        output: tensor
        '''
        batch_size, N_channels, H_layer, W_layer  = attention_map.shape
        self.binary_map = torch.zeros((batch_size, N_channels, H_layer, W_layer)).to(attention_map.device)

        if self.sigma is None:
            feature_sigma = 1
        else:
            feature_sigma = self.sigma

        for b in range(batch_size):
            attn_mean = torch.mean(attention_map[b], dim = (1,2))
            attn_std = torch.std(attention_map[b], dim = (1,2))
            for channel in range(N_channels):            
                self.binary_map[b,channel] = (attention_map[b,channel] > (attn_mean[channel] + feature_sigma*attn_std[channel])) * 1.0
        return self.binary_map
    
    def weighted_feature_map(self, attention_map):
        """
        this weigths the binary map based on original feature map
        """
        batch_size, N_channels, H_layer, W_layer  = attention_map.shape
        channel_weights = torch.mean(attention_map, axis=(2,3))  # Take averages for each channel-gradients
        feat_map = torch.zeros((batch_size, 1, H_layer, W_layer)).to(attention_map.device)

        for b in range(batch_size):
            for channel in range(N_channels): 
                feat_map[b,0] += channel_weights[b,channel] * self.binary_map[b,channel]
            feat_map[b,0] = (feat_map[b] - torch.min(feat_map[b])) / (torch.max(feat_map[b]) - torch.min(feat_map[b]))

        return feat_map

    def get_fem(self, feature_map):
        """
        takes feature maps and returns corresponding fem map of the same size
        """
        self.binary_maps = self.get_binary_map(feature_map)
        feat_maps = self.weighted_feature_map(feature_map)
        return feat_maps