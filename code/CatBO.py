import os, torch, hydra, tqdm
import pandas as pd
import numpy as np
from omegaconf import DictConfig,OmegaConf
import Utils, Surrogates
from copy import deepcopy

class BO():
    def __init__(self, cfg,seed=1, seq_table=None, seq_idx_arr=None, max_length=None):
        print (f" Seed: {seed} ")
        self.cfg = cfg
        self.cfg.curr_seed=seed
        self.PATH_DIR=Utils.SAVE_PATH(cfg,seed)
        self.save_path_dir=self.PATH_DIR._path
        self.pool_df=deepcopy(seq_table)
        self.pool_arr=deepcopy(seq_idx_arr)
        self.max_length=max_length

        num_rows=int(cfg.max_evals * cfg.batch)
        if self.cfg.model.acq.func=='random':
            self.output=pd.DataFrame(np.nan, index=np.arange(num_rows), columns=['Index','LastProtein','BestProtein','LastValue','BestValue'])
            self.output=self.output.astype(dtype={"Index": str,"LastValue":'float64',"BestValue":'float64',"LastProtein":str,"BestProtein":str})
        else:
            self.output = pd.DataFrame(np.nan, index=np.arange(num_rows),
                                    columns=[ "Index","LastValue","BestValue","LastProtein","BestProtein","TrustRegion","TR_boundary"],)
            self.output=self.output.astype(dtype={"Index": str,"LastValue":'float64',"BestValue":'float64',
                                                "LastProtein":str,"BestProtein":str, "TrustRegion":'float64',"TR_boundary":'float64'})
        
        self.predictions_df = pd.DataFrame(np.nan, index=np.arange(num_rows),columns=['Index', 'Sequence', 'PredMean', 'PredStd', 'TrueY'])
        self.predictions_df = self.predictions_df.astype(dtype={'Index': str, 'Sequence': str, 'PredMean': 'float64', 'PredStd': 'float64', 'TrueY': 'float64'})
    #============ Save result in DataFrame ============#
    def results(self, optim, x, itern):
        Y = np.array(optim.global_fX)
        
        argmin = np.argmin(Y[: (itern + 1)])
        x_best=Utils.array_idx_to_aa(optim.global_X[: (itern + 1)][argmin].flatten())
        x_best=''.join(filter(lambda s: s != '_', list(x_best)))
            
        if self.cfg.model.acq.func=='random':
            self.output.iloc[itern, :] =[str(itern),x[0],x_best,round(Y[-1][-1].item(),3),round(float(np.min(Y[: (itern + 1)])),3)]
        else:
            self.output.iloc[itern, :] = [str(itern), round(Y[-1][-1].item(),3), round(float(np.min(Y[: (itern + 1)])),3),
                                            x[0], x_best, optim.TR_count,optim.search_space.length]
    def SAVE(self, optim) -> None:
        self.output.to_csv(self.PATH_DIR.OUTPUT)
        self.predictions_df.to_csv(self.PATH_DIR.PRED_OUTPUT,index=False)
    #============ Run Exp ============#
    def RUN(self,):
        if not os.path.exists(self.save_path_dir):
            os.makedirs(self.save_path_dir)
        optim = Surrogates.optimizer(cfg=self.cfg, pool_df=self.pool_df, pool_arr=self.pool_arr, max_length=self.max_length)

        itern,init_ls=0,[]
        pbar=tqdm.trange(self.cfg.max_evals, position=0, colour="red", leave=True)
        for itern in pbar:
            x_next,y_next,gp_log,pred_stats = optim.suggest(int(self.cfg.batch))
            
            if (x_next is not None):
                if (itern ==0) | optim.X_init_restart:
                    for idx in range(0, optim.y_init.shape[0]):
                        init_ls.append([optim.X_init_aa_j[idx],round(optim.y_init[-idx].item(),3),optim.TR_count])
                self.results(optim, x_next, itern)
    
                # Get prediction for the selected point
                if pred_stats is not None:
                    self.predictions_df.iloc[itern, :] = [str(itern), x_next[0], round(pred_stats['mean_original'], 3), round(pred_stats['std_original'], 6), round(y_next[0][0], 3)]

                self.SAVE(optim)


@hydra.main(version_base=None, config_path='config', config_name='config')
def Cat_BO(cfg:DictConfig, t=0) -> None:
    print (f'Model: {cfg.based_model} | kernel: {cfg.model.kernel.type} | seq_type: {cfg.seq_len_opt} | Target antigen: {cfg.antigen} ')
    seq_table=pd.read_csv(cfg.table_dir,index_col='seq')
    seq_idx_arr=np.load(cfg.table_pad)
    max_length=seq_idx_arr.shape[1]
    while (t<len(cfg.seeds)):
        antbo=BO(cfg,seed=cfg.seeds[t],seq_table=seq_table, seq_idx_arr=seq_idx_arr, max_length=max_length)
        antbo.RUN()
        del antbo
        torch.cuda.empty_cache()
        t += 1

if __name__ == '__main__':
    Cat_BO()