from typing import  Any, Dict
import numpy as np
import random, torch,scipy
from copy import deepcopy
import pandas as pd
import Search_strategies, Surrogates, Utils

###############################################################################
# AntBO algrithm is from "Toward real-world automated antibody design with    # 
# combinatorial Bayesian optimization (Cell report 2022)"                     #
# https://github.com/huawei-noah/HEBO/AntBO.git                               #
#                                                                             #
# Copyright (c) 2018 .(MIT License)                                           #
###############################################################################

class optimizer: # Build wrapper class to use an optimizer in benchmark
    def __init__(self, cfg: Dict[str, Any]=None, guided_restart: bool = True, 
                 pool_df=None, pool_arr=None, max_length =None):
        
        """
        Args:
            config (-> n_categories): list. 
            e.g. [2, 3, 4, 5] -- denotes there are 4 categorical variables, 
            with numbers of categories being 2, 3, 4, and 5 respectively.

            guided_restart: whether to fit an auxiliary GP over the best points 
            encountered in all previous restarts, and sample the points with maximum variance for the next restart.
            
            table_of_candidates: if not None, the suggestions should be taken from 
            this list of candidates given as a2d array of aas indices.

            f : function handle
            lb : Lower variable bounds, numpy.array, shape (d,).
            ub : Upper variable bounds, numpy.array, shape (d,).
        """

        # Maps the input order
        self.cfg=cfg 
        self.pool_df=pool_df 
        self.pool_arr=pool_arr    
        self.max_length=max_length
        self.n_categories = np.array([20] * self.max_length) 
        self.cdr_constraints = cfg.model.cdr_constraints
        
        self.guided_restart = guided_restart 
        self.n_onehot = int(np.sum(self.n_categories)) 
       
        self.TR_count=1
        self.dtype = torch.float64
        self.device = torch.device("cuda") 
        # One-hot bounds
        self.lb = np.zeros(self.n_onehot)
        self.ub = np.ones(self.n_onehot)
        # True dim is simply the number of parameters (do not care about one-hot encoding etc).
        self.dim = len(self.lb)

        self.history = []
        
        # keep track of the best X and fX in each restart
        self.best_X_each_restart, self.best_fX_each_restart = None, None
        self.auxiliary_gp = None

        # Append data to the global history
        self.global_X = np.zeros((0, self.max_length))
        self.global_fX = np.zeros((0, 1))

        # define search_space
        self.search_space = Search_strategies.CASMO(cfg=self.cfg, pool_arr=self.pool_arr, max_length=self.max_length)

    def restart(self):
        if self.guided_restart and len(self.search_space._fX): # ucb-restart
            best_idx = self.search_space._fX.argmin()
            if self.best_fX_each_restart is None:
                self.best_fX_each_restart = deepcopy(self.search_space._fX[best_idx])
                self.best_X_each_restart = deepcopy(self.search_space._X[best_idx])
            else:
                self.best_fX_each_restart = np.vstack((self.best_fX_each_restart, deepcopy(self.search_space._fX[best_idx])))
                
                self.best_X_each_restart = np.vstack(
                    (self.best_X_each_restart, deepcopy(self.search_space._X[best_idx])))

            X_tr_torch = torch.tensor(self.best_X_each_restart, dtype=torch.float32).reshape(-1, self.max_length)
            fX_tr_torch = torch.tensor(self.best_fX_each_restart, dtype=torch.float32).view(-1)
            

            # Train the auxiliary
            self.auxiliary_gp, _ = Surrogates.train_gp(train_x=X_tr_torch, train_y=fX_tr_torch, 
                                                      use_ard=False, n_training_steps=300,config=self.config)

            # Generate random points in a Thompson-style sampling
            X_init, _ = Utils.space_fill_table(self.cfg.model.acq.n_cand, pool=self.pool_arr)

            with torch.no_grad():
                X_init_torch=torch.tensor(X_init).int()
                self.auxiliary_gp.eval()
                # LCB-sampling
                y_cand_mean = self.auxiliary_gp(X_init_torch).mean.cpu().detach().numpy()
                y_cand_var  = self.auxiliary_gp(X_init_torch).variance.cpu().detach().numpy()
                y_cand = y_cand_mean - 1.96 * np.sqrt(y_cand_var)

            self.X_init = np.ones((self.n_init, self.max_length))
            indbest = np.argmin(y_cand)
            # The initial trust region centre for the new restart
            centre = deepcopy(X_init_torch[indbest, :].cpu().detach().numpy())
            # The centre is the first point to be evaluated
            self.X_init[0, :] = deepcopy(centre)

            # sample
            n_sample = self.n_init - 1
            pool_arr = deepcopy(self.pool_arr)

            # compute hamming distance with centre
            hamming_dist = scipy.spatial.distance.cdist(pool_arr, centre.reshape(1, -1), "hamming")
            hamming_dist = hamming_dist.flatten() * centre.shape[-1]
            
            # discard center and points th
            upper_hamming_dist = self.search_space.length_init
            filtr = np.logical_and(hamming_dist <= upper_hamming_dist, hamming_dist > 0)
            pool_arr = pool_arr[filtr]
            self.X_init[1:],self.pool_arr = Search_strategies.space_fill_table(n_sample, pool=pool_arr) # idx_p
            self.X_init_aa_p=Utils.array_idx_to_aa(self.X_init)
            del X_tr_torch, fX_tr_torch, X_init_torch

        else:  
            # If guided restart is not enabled, 
            # simply sample a number of points equal to the number of evaluated (without ucb-restart)
            self.search_space._initialized_parameters()
            X_init=pd.read_csv(self.cfg.init_seq)["seq"].tolist()
            self.X_init_aa_p,self.X_init_idx_p=Utils.padding(X_init,self.max_length)
            self.X_init=np.array(self.X_init_idx_p)

        # Calculate y for initial x 
        self.n_init=self.X_init.shape[0]
        self.X_init_aa=Utils.remove_padding(self.X_init_aa_p)
        self.X_init_aa_j=[''.join(x) for x in self.X_init_aa]
        if self.cfg.precalculated:
            self.y_init=self.pool_df[self.pool_df.index.isin(self.X_init_aa_j)]['labels'].values.reshape(-1, 1)
        else:
            self.y_init=self.f_obj.compute(self.X_init_aa_j)
        
        self.search_space._initialized_parameters()
        self.search_space._X =  deepcopy(self.X_init)
        self.search_space._fX = deepcopy(self.y_init)

    def suggest(self, batch_size): 
        self.X_init_restart=False
        if len(self.search_space._X) == 0: # Remember the batch size on the first call to suggest
            gp_log=None
            self.batch_size=batch_size
            self.search_space.batch_size = self.batch_size
            self.restart()
            
        if len(self.search_space._X) > 0:  # Use random points if we can't fit a GP
            
            X = deepcopy(self.search_space._X)
            fX = copula_standardize(deepcopy(self.search_space._fX).ravel())

            if self.cfg.model.acq.func =='ts_gp':
                pool_arr = deepcopy(self.pool_arr)
                fX_original = deepcopy(self.search_space._fX).ravel()
                X_next, gp_log, pred_stats = self.search_space.suggest_candidate(X=X, fX=fX,length=self.search_space.length,pool_arr=pool_arr,fX_original=fX_original)

            elif self.cfg.model.acq.func == 'random':
                X_next=random.sample(list(self.pool_arr),self.batch_size)
                
        if (X_next is None) | (X_next in self.global_X.astype(int).tolist()):
            y_next=None
            self.search_space.failure_counter += 1
            self.search_space._evaludate_TR()
        else:
            # Send an observation of a suggestion back to the optimizer.
            X_next_aa=Utils.idx_to_seq(Utils.remove_padding(X_next))
            y_next=self.pool_df[self.pool_df.index.isin(X_next_aa)]['labels'].values.reshape(-1, 1)

            if self.pool_arr is not None:
                self.pool_arr = Utils.update_table(original_table=self.pool_arr, observed_candidates=X_next)
            
            # Evaluation
            if len(self.search_space._fX) >= self.n_init > 0:
                self.search_space._adjust_length(y_next)
                self.search_space._evaludate_TR()

            # Update budget and append data
            self.search_space.n_evals += len(X_next) 
            self.search_space._X = np.vstack((self.search_space._X, deepcopy(X_next)))
            self.search_space._fX = np.vstack((self.search_space._fX, y_next))

            # Save the full history
            self.global_X = np.vstack((self.global_X, deepcopy(X_next)))
            self.global_fX = np.vstack((self.global_fX, y_next))

        # Check for a restart
        if (self.search_space.length <= self.search_space.length_min):
            self.restart()
            self.TR_count+=1
            self.X_init_restart=True
        if self.cfg.model.acq.func =='ts_gp':
            return (X_next_aa,y_next,gp_log, pred_stats)
        elif self.cfg.model.acq.func == 'random': 
            return (X_next_aa,y_next,None,None)

def order_stats(X):
    _, idx, cnt = np.unique(X, return_inverse=True, return_counts=True)
    obs = np.cumsum(cnt)  # Need to do it this way due to ties
    o_stats = obs[idx]
    return (o_stats)

def copula_standardize(X):
    X = np.nan_to_num(np.asarray(X))  # Replace inf by something large
    assert X.ndim == 1 and np.all(np.isfinite(X))
    o_stats = order_stats(X)
    quantile = np.true_divide(o_stats, len(X) + 1)
    X_ss = scipy.stats.norm.ppf(quantile)
    return (X_ss)