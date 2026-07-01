from .GP import train_gp
from .Kernels import CategoricalOverlap,TransformedCategorical,DictionaryKernel
from .Bayesian_surrogate  import * #LAPEFTBayesOptLoRA
from .LLM_GP import LLMGPConfig, LLMGPBayesOptLoRA  # new LoRA-GP
from .SNGP_projection import SNGPpConfig, SNGPpBayesOptLoRA
from .SNGP_trainable import SNGPtConfig, SNGPtBayesOptLoRA
from .SNGP_all import SNGPAllConfig, SNGPAllBayesOptLoRA
from .Laplace import Laplace_BNN, Laplace_config
from .LLM_regressor import LLM_reg, LLMGP_reg, add_all_special_tokens, DataProcessor
from .Cat_optimizer import optimizer
from enum import Enum


class kernel_type(Enum): 
    co = CategoricalOverlap
    tco = TransformedCategorical
    hed = DictionaryKernel