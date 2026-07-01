import typing, torch, Utils, math
from torch import nn
import torch.utils.data as data_utils
import pandas as pd
from transformers import (PreTrainedTokenizer, DataCollatorWithPadding)
from datasets import Dataset 
from datasets.utils.logging import disable_progress_bar
from typing import *
disable_progress_bar()

###############################################################################
# lapeft-bayesopt algrithm is from "A Sober Look at LLMs for Material         #
# Discovery: Are They Actually Good for Bayesian Optimization Over Molecules?"#          
# https://github.com/wiseodd/lapeft-bayesopt.git                              #
#                                                                             #
# Copyright (c) 2024 Agustinus Kristiadi (MIT License)                        #
###############################################################################

def average_llm_features(feats, input_ids, pad_token_id):
    # Masking---0 for everything after <eos> and 1 otherwise
    mask = ~input_ids.eq(pad_token_id).to(feats.device)
    mask = mask[:, :, None].float()  # (batch_size, seq_len, 1)
    #  (batch_size, 1, hidden_size) / (batch_size, 1, 1) -> (batch_size, 1, hidden_size)
    feats = (feats * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
    return feats

def extract_last_llm_features(feats, input_ids, eos_token_id):
    # Find the last token position (before padding)
    eos_mask = input_ids.eq(eos_token_id).to(feats.device)
    if len(torch.unique_consecutive(eos_mask.sum(1))) > 1:
        raise ValueError("All examples must have the same number of <eos> tokens.")
    batch_size, _, hidden_size = feats.shape
    feats = feats[eos_mask, :]  # (batch_size, hidden_size)
    feats = feats.view(batch_size, -1, hidden_size)[:, -1, :]
    return feats

def add_all_special_tokens (tokenizer: PreTrainedTokenizer) -> None: #  ADD_SPECIAL_TOKENS
    special_token_keys = ["unk_token","bos_token","eos_token","pad_token","mask_token",]
    special_token_values = ["<unk>","<s>","</s>","<pad>","<mask>",]
    for key, value in zip(special_token_keys, special_token_values):
        tokenizer.add_special_tokens({key: value})

#  Base class for all Bayesian optimization datasets (always regression)
class DataProcessor:
    def __init__(self,tokenizer: PreTrainedTokenizer,batch_size=30,max_length=20):

        self.num_outputs = 1
        self.tokenizer = tokenizer
        
        # To be defined in subclasses
        self.x_col = 'seq'
        self.target_col = 'labels'
        self.batch_size=batch_size
        self.max_length=max_length
        
    def get_dataloader(self, x=None, y=None, dataset=None,shuffle=False,append_eos=True,) -> data_utils.DataLoader:
        if len(x) > 20: 
            batch_bool=True
            batch_size= self.batch_size
        else:
            batch_bool=False
            batch_size=len(x)

        if y is not None:
            dataset=Dataset.from_dict({'seq':x, 'labels':torch.Tensor(y).unsqueeze(1)})
            
        else: dataset=Dataset.from_dict({'seq':x})
        
        dataset = dataset.map(lambda x: self.tokenizer(x['seq'], padding="max_length", 
                                                       max_length=self.max_length, truncation=True, 
                                                       return_token_type_ids=False, 
                                                       return_special_tokens_mask=False),
                              remove_columns=['seq'])
        return data_utils.DataLoader(dataset, batch_size=batch_size,shuffle=shuffle,
                                     collate_fn=DataCollatorWithPadding(self.tokenizer),)
        
class BaseLLMRegressor(nn.Module):
    """
    Abstract class for LLM regressor surrogate model.

    Arguments:
    ----------
    tokenizer:
        Huggingface tokenizer

    reduction: LLMFeatureType.{FIRST_TOKEN, LAST_TOKEN, AVERAGE}
        How to reduce the last (batch_size, seq_len, feature_dim) LLM feature over the seq_len dim

    feature_dim: int
        Feature dimensionality (see above) of the last layer LLM features

    n_hidden_units: int
        Number of hidden units of each layer of the regression head

    n_outputs: int
        Number of regression head's outputs. Should equal the number of objectives in BO.
    """

    def __init__(self, tokenizer, reduction=None,
                 feature_dim=None, n_hidden_units=100, n_outputs=1,head_dropout=0.0,):
        super().__init__()
        self.tokenizer = tokenizer
        self.reduction = reduction
        self.feature_dim = feature_dim
        self.n_hidden_units = n_hidden_units
        self.n_outputs = n_outputs
        #dropout =nn.Dropout(p=0.3)
        
        # linear1, nn.ReLU(),dropout,
        self.head = nn.Sequential(
            nn.Linear(self.feature_dim, self.n_hidden_units),
            nn.ReLU(),
            nn.Dropout(p=head_dropout),
            
            nn.Linear(self.n_hidden_units, self.n_hidden_units),
            nn.ReLU(),
            nn.Dropout(p=head_dropout),
            
            nn.Linear(self.n_hidden_units, self.n_hidden_units),
            nn.ReLU(),
            nn.Dropout(p=head_dropout),

            nn.Linear(self.n_hidden_units, self.n_outputs),)

    def forward_features(self, data):
        """
        Given Huggingface's batch, return the last LLM features

        Arguments:
        ----------
        data: UserDict
            A dict from Huggingface dataloader. E.g. {'input_ids': ..., 'attention_mask': ...}
        """
        raise NotImplementedError

    def forward(self, data):
        feat = self.forward_features(data)
        
        if self.reduction == 'first_token':
            feat = feat[:, 0, :]
        elif self.reduction == 'last_token':
            feat = extract_last_llm_features(feat, data["input_ids"], self.tokenizer.eos_token_id)
        elif self.reduction == 'average':
            feat = average_llm_features(feat, data["input_ids"], self.tokenizer.pad_token_id)

        feat = feat.squeeze(1)
        return self.head(feat)

    def freeze_params(self):
        for p in self.feature_extractor.parameters():
            p.requires_grad = False

    def unfreeze_params(self):
        for p in self.feature_extractor.parameters():
            p.requires_grad = True
            
class LLM_reg(BaseLLMRegressor):
    def __init__(self,model_type,model_dir,tokenizer,
                 reduction='average',
                 n_hidden_units=100,
                 n_outputs=1,
                 n_layer=None,
                 head_dropout=0.0,):

        config = Utils.LLM_CONFIG(Utils.LLM_CONFIG[model_type]).value.from_pretrained(model_dir)
        config.dropout_rate = 0
        
        feature_extractor=Utils.LLM_MODEL(Utils.LLM_MODEL[model_type]).value.from_pretrained(model_dir, config=config)
        super().__init__(tokenizer=tokenizer,
                         reduction=reduction,
                         feature_dim=feature_extractor.config.hidden_size,
                         n_hidden_units=n_hidden_units,
                         n_outputs=n_outputs,
                         head_dropout=head_dropout,)
        
        self.config = config
        self.feature_extractor = feature_extractor
        
    def forward_features(self, data):
        input_ids = data["input_ids"]
        device = next(self.parameters()).device
        if isinstance(input_ids, typing.List):
            input_ids=torch.LongTensor(input_ids).unsqueeze(0).to(device, non_blocking=True)
        else:
            input_ids = input_ids.to(device, non_blocking=True)
        feat = self.feature_extractor(input_ids).last_hidden_state
        return feat
   
    def embedding_extractor(self,data):
        feat = self.forward_features(data)

        if self.reduction == 'first_token':
            feat = feat[:, 0, :]
        elif self.reduction == 'last_token':
            feat = extract_last_llm_features(feat, data["input_ids"], self.tokenizer.eos_token_id)
        elif self.reduction == 'average':
            feat = average_llm_features(feat, data["input_ids"], self.tokenizer.pad_token_id)

        feat = feat.squeeze(1)
        return(feat) 