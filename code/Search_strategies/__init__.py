from enum import Enum
import numpy as np
from copy import deepcopy
import torch
from Utils.Helpers import * 

from .Acquisition import thompson_sampling_llm,thompson_sampling_gp
from .Sampling_continuous import Continuous_TR

def to_device(data):
    return {k: torch.LongTensor(v).unsqueeze(0).to("cuda") for k, v in data.items()}

def get_dim_info(n_categories): #DIM_INFO
    dim_info, offset = [], 0
    for i, cat in enumerate(n_categories):
        dim_info.append(list(range(offset, offset + cat)))
        offset += cat
    return dim_info

n_categories=np.array([20] *11).astype(int)
cat_dims=get_dim_info(n_categories)

#============ CDRH3_Constraints ============#
def CDRH3_constraints(x): # AntBO_CDRH3_CONSTRAINTS
    """ Constraints on CDR3 sequence"""
    x_to_seq, charge = ''.join(idx_to_AA[int(aa)] for aa in x), 0

    #(1) Check repeats in a sequence
    count = max([sum(1 for _ in group) for _, group in groupby(x_to_seq)])
    c1 = False if count > 5 else True

    #(2) Check net charge
    for char in x_to_seq:
        charge += int(char == 'R' or char == 'K') + 0.1 * int(char == 'H') - int(char == 'D' or char == 'E')
    c2= False if (charge > 2.0 or charge < -2.0) else True

    #(3) Check it should not contain a glycosylation motif
    c3 = False if re.search(N_glycosylation_pattern, x_to_seq) else True

    constr = c1,c2,c3
    return (np.all(constr))

class acqfunc(Enum):
    ts_llm = thompson_sampling_llm
    ts_gp=thompson_sampling_gp