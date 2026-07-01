from pathlib import Path
import numpy as np
import pandas as pd
from typing import Optional,  Any, Dict
import os, scipy, torch

#============= Save =============# 
class SAVE_PATH(): # SAVE_PATH
    def __init__(self,cfg: Optional[dict] = None, seed:int= None):
        self.cfg=cfg
        if cfg.init_seq is not None:
            init_file=cfg.init_seq.split('/')[-1][:-4]
        else: init_file= "random"

        if cfg.based_model =="Discrete_BO":
            path: str = (
                f"{cfg.save_path}/{cfg.antigen}/{cfg.model.kernel.type}/{init_file}_seed_{seed}")
            
        elif cfg.based_model == 'AbL3BO':
            path: str = (
                f"{cfg.save_path}/{cfg.antigen}/{cfg.model.model_type}_{cfg.model.para_updated}/{cfg.model.uncertainty_mode}/{init_file}_seed_{seed}")
        
        elif cfg.based_model =='RS':
           path: str = (f"{cfg.save_path}/{cfg.antigen}/random/{init_file}_seed_{seed}")
    
        self._path=os.path.abspath(path)
        
        if not os.path.exists(self._path):
            os.makedirs(self._path)

    @property
    def OUTPUT(self)->str: # csv file
        return os.path.join(self._path, f"batch{self.cfg.batch}_results.csv")
    
    @property
    def PRED_OUTPUT(self)->str: # csv file
        return os.path.join(self._path, f"batch{self.cfg.batch}_prediction.csv")
    

#============= Conversion =============# 
AA = '_ACDEFGHIKLMNPQRSTVWY'
AA_to_idx = {aa: i for i, aa in enumerate(AA)}
idx_to_AA = {value: key for key, value in AA_to_idx.items()}
N_glycosylation_pattern = 'N[^P][ST][^P]'

def idx_to_seq (x): # IDX_2_SEQ
    seqs = []
    for seq in x:
        seqs.append(''.join(idx_to_AA[int(aa)] for aa in seq))
    return seqs

def OHE_2_ORDINAL(x, categorical_dims): #onehot2ordinal
    """Convert one-hot representation of strings back to ordinal representation."""
    from itertools import chain
    if x.ndim == 1:
        x = x.reshape(1, -1)
    categorical_dims_flattned = list(chain(*categorical_dims))
    # Select those categorical dimensions only
    x = x[:, categorical_dims_flattned]
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)
    res = torch.zeros(x.shape[0], len(categorical_dims), dtype=torch.float32)
    for i, var_group in enumerate(categorical_dims):
        res[:, i] = torch.argmax(x[:, var_group], dim=-1).float()
    return res

def padding(x:list, max_length:int) -> list:
    init_w_pad_idx,init_w_pad_aa=[],[]
    for i in x:
        if len(list(i)) < max_length:
            pad=max_length-len(list(i))
            init_w_pad=list(i)+['_']*pad
        else:
            init_w_pad=list(i)
        init_w_pad_idx.append(list(map(AA_to_idx.get,init_w_pad)))
        init_w_pad_aa.append(init_w_pad)
    return(init_w_pad_aa,init_w_pad_idx)

def remove_padding(x:list) -> list:
    remove=['_',0]
    out_wo_pad=[]
    for seq in x: 
        seq_wo_pad=[i for i in seq if i not in remove]
        out_wo_pad.append(seq_wo_pad)
    return (out_wo_pad)

def TO_ARRAY(arr: np.ndarray, conversion_dic: Dict[Any, Any], end_type: Optional) -> np.ndarray: #convert_array
    new_arr = np.copy(arr).astype(object)
    for k, v in conversion_dic.items():
        new_arr[new_arr == k] = v
    if end_type is not None:
        new_arr = new_arr.astype(end_type)
    return new_arr

def array_idx_to_aa(idx: np.ndarray) -> np.ndarray: # ARRAY_IDX_2_AA
    return TO_ARRAY(arr=idx, conversion_dic=idx_to_AA, end_type=None)

def array_aa_to_idx(aas: np.ndarray) -> np.ndarray: # convert_array_aas_to_idx ARRAY_AA_2_IDX
    return TO_ARRAY(arr=aas, conversion_dic=AA_to_idx, end_type=int)

def arr_table_aa_to_idx(tabular_search_csv: str) -> np.ndarray: # ARRAY_TABLE_AA_2_IDX
    """Return array of antigens where each row corresponds to an antigen given by the index of its AA"""
    data = pd.read_csv(tabular_search_csv, index_col=None)[['seq']].values
    assert data.shape[-1] == 1
    arr = np.array([list(c for c in x) for x in data.flatten()],dtype=object)
    return array_aa_to_idx(arr)

def update_table(original_table: np.ndarray, observed_candidates: np.ndarray,
                 ) -> np.ndarray: #update_table_of_candidates UPDATE_TABLE
    """ Update the table of candidates, removing the newly observed candidates from the table
    Args:
        original_table: table of candidates before observation
        observed_candidates: new observed points
        check_candidates_in_table: whether the observed candidates should be in the original_table or not
    Returns:
          Updated original_table
    """
    for candidate in observed_candidates:
        candidate=np.array(candidate)
        filtr = np.all(original_table == candidate.reshape(1, -1), axis=1)
        try:
            original_table = original_table[~filtr]
        except: original_table=original_table
    return original_table

def space_fill_table(n_pts: int, pool: np.ndarray) -> np.ndarray: #SPACE_FILL_TABLE
    """
    Sample points from a table of candidates
    Args:
        n_pts: number of points to sample => 1100
        table_of_candidates: 2d array from which to sample points
    Returns:
        samples: 2d array with shape (n_pts, n_dim) taken from table_of_candidates
    """
    selected_inds = set()
    candidates = np.zeros((n_pts, pool.shape[-1]))
    ind = np.random.randint(0, len(pool))
    selected_inds.add(ind)
    candidates[0] = pool[ind]  # sample first point at random
    i = 1
    for i in range(1, min(n_pts, 100)):  # sample the first 100 points with a space-filling strategy
        # compute distance among table_of_candidates and already_selected candidates
        distances = scipy.spatial.distance.cdist(pool, candidates[:i], metric="hamming")
        distances[distances == 0] = -np.inf  # penalize already selected points
        mean_dist = distances.mean(-1)
        max_mean_dist = mean_dist.max()

        # sample among best
        ind = np.random.choice(np.arange(len(pool))[mean_dist == max_mean_dist])
        selected_inds.add(ind)
        candidates[i] = pool[ind]

    # Update the table of candidates, removing the selected candidates from the table
    remaining_inds = [ind for ind in range(len(pool)) if ind not in selected_inds]
    pool=pool[remaining_inds]

    return (candidates,pool)