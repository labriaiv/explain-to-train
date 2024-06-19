from einops import rearrange, repeat, reduce
import torch
import numpy as np
import torch.nn.functional as F
from fem_vit import FEM

class DividedAttentionRollout():
  '''
  This class is used to combine the divided space and time attentions computed by the
  TimeSformer model. The functions have been adapted for the Rollout FEM from: 
  https://github.com/yiyixuxu/TimeSformer-rolled-attention
  '''
  def __init__(self, model, **kwargs):
    self.model = model
    self.hooks = []
    self.explainer = FEM()
  
  def combine_divided_attention_fem(self,attn_t, attn_s):
    ## time attention
    # add cls_token to attn_t as an identity matrix since it only attends to itself
    I = torch.eye(attn_t.size(-1))
    I_ = repeat(I, 'p t -> j p t', j = attn_t.size(1)).unsqueeze(0).to(attn_t.device)
    attn_t = torch.cat([I_,attn_t], 0)
    attn_t = attn_t / attn_t.sum(-1)[...,None]
    ## space attention
    # adding residual and renormalize
    I = torch.eye(attn_s.size(-1))[None,...].to(attn_s.device)
    I = repeat(I, 'j p t -> j k p t', k = attn_s.size(1))
    attn_s = attn_s +  I
    attn_s = attn_s / attn_s.sum(-1)[...,None]
    ## combine the space and time attention
    attn_ts = torch.einsum('thpk, khtq -> hptkq', attn_s, attn_t)
    # splice out the attention for cls_token
    attn_cls = attn_ts[:,0,:,:,:]
    # average the cls_token attention and repeat across the frames
    attn_cls_a = attn_cls.mean(dim=1)
    attn_cls_a = repeat(attn_cls_a, 'a p t -> a j p t', j = 8)
    # add it back
    attn_ts = torch.cat([attn_cls_a.unsqueeze(1),attn_ts[:,1:,:,:,:]],1)
    return(attn_ts)


  def __call__(self, input_tensor):
    self.model.zero_grad()
    self.time_attentions = []
    self.space_attentions = []
    self.attentions = []
    with torch.no_grad():
      _ = self.model(input_tensor)
      for idx, blocks in enumerate(self.model.model.blocks):
        # For each later get the attentions
        space_attn, time_attn = blocks.attn.attention_map, blocks.temporal_attn.attention_map
        # Combine space and time
        combined_attn = self.combine_divided_attention_fem(time_attn,space_attn)
        if idx == 0:
          # Rollout without avg over the heads
          p,t = combined_attn.shape[1],combined_attn.shape[2]
          result = torch.eye(p*t).to(combined_attn.device)
          result = repeat(result, 'p t -> j p t', j = combined_attn.shape[0])
        combined_attn = rearrange(combined_attn, 'h p1 t1 p2 t2 -> h (p1 t1) (p2 t2)')
        result = torch.matmul(combined_attn, result)
      mask = rearrange(result, 'h (p1 t1) (p2 t2) -> h p1 t1 p2 t2', p1 = p, p2=p)
      mask = mask.mean(dim=2)
      # Use the FEM to retain only imp features from the different heads
      attribution_map = self.explainer.get_fem(mask[:,0,1:,:].unsqueeze(0))[0,0]
      width = int(attribution_map.size(0)**0.5)
      attribution_map = rearrange(attribution_map, '(h w) t -> t h w', w = width)
    return(attribution_map)