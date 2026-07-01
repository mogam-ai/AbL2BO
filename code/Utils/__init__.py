from enum import Enum
from .Helpers import *
from transformers import (RobertaTokenizer, T5Tokenizer, BertTokenizer,
                          RobertaConfig, T5Config, BertConfig,
                          RobertaModel, T5EncoderModel, BertModel)


class LOAD_TOKENIZER(Enum):
    Roberta = RobertaTokenizer
    T5 = T5Tokenizer
    Bert = BertTokenizer
    
class LLM_CONFIG(Enum):
    Roberta = RobertaConfig
    T5 = T5Config
    Bert = BertConfig
    
class LLM_MODEL(Enum):
    Roberta = RobertaModel
    T5 = T5EncoderModel
    Bert = BertModel