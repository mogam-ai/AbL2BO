import time, tqdm, torch, hydra
import pandas as pd
import numpy as np
from datetime import datetime
from peft import LoraConfig, get_peft_model
from omegaconf import DictConfig,OmegaConf
from hydra.utils import instantiate
import Search_strategies,Utils,Surrogates

###############################################################################
# AbL2BO is described in detail in the paper                                  #
# "Large Language Model Surrogates for Bayesian Optimization of Antibody      #
# Sequences (2026)"                                                           #
#                                                                             #
# Copyright (c) 2026 MOGAM :: Institute for Biomedical Research (MIT License) #
###############################################################################

def INIT_DATA(table=None):
    df=pd.read_csv(table)
    x_train=df["seq"].tolist()
    y_train=df['labels'].to_numpy().reshape(-1, 1)
    return (x_train,y_train)

def Y_TRANSFORM(y, maximize: bool):
    return y if maximize else -y

def RUN(cfg,seed=1,pool_df=None):
    print (f' Seed: {seed}')
    PATH_DIR=Utils.SAVE_PATH(cfg,seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    Lora_Head_loss_dict,Head_loss_dict,X_next_ls={},{},[]
    cfg.curr_seed=seed
    output=pd.DataFrame(np.nan,index=np.arange(cfg.max_evals),columns=['Index','LastProtein','BestProtein','LastValue','BestValue'])
    output=output.astype(dtype={'Index':str,'LastProtein':str,'BestProtein':str,'LastValue':'float64','BestValue':'float64'})
    
    predictions_df = pd.DataFrame(np.nan, index=np.arange(cfg.max_evals),columns=['Index', 'Sequence', 'PredMean', 'PredStd', 'TrueY'])
    predictions_df = predictions_df.astype(dtype={'Index': str, 'Sequence': str,'PredMean': 'float64', 'PredStd': 'float64', 'TrueY': 'float64'})

    pool_df=pd.read_csv(cfg.table_dir)
    if not cfg.maximization:
        pool_df['labels']=-pool_df['labels']
    max_length=len(max(pool_df['seq'].tolist(),key=len))
    
    # Set init input 
    x_train,y_train = INIT_DATA(table=cfg.init_seq)
    if not cfg.maximization:
        y_train=-y_train

    tokenizer = Utils.LOAD_TOKENIZER(Utils.LOAD_TOKENIZER[cfg.aci]).value.from_pretrained(cfg.model.token_dir)
    Surrogates.add_all_special_tokens(tokenizer)

    data_processor_cfg=instantiate(config=cfg.model.data_processor, _convert_="all")
    data_processor_cfg['max_length']=max_length
    data_processor=Surrogates.DataProcessor(tokenizer,**data_processor_cfg)

    # Prepare the BO loop
    best_y= None
    idx_best = torch.argmax(torch.Tensor(y_train.flatten())).item()
    best_x = x_train[idx_best] 

    #Load a foundation model with a regression head attached
    def get_model_updated():
        if cfg.model.uncertainty_mode == "llmgp":
            model = Surrogates.LLMGP_reg(tokenizer=tokenizer, **cfg.model.regressor, **cfg.model.llmgp_head)
        else:
            model = Surrogates.LLM_reg(tokenizer=tokenizer, **cfg.model.regressor)
        # Attach LoRA or any other PEFT on the foundation model
        lora_cfg = instantiate(cfg.model.lora, _convert_="all")
        lora_config = LoraConfig(**lora_cfg)
        lora_model = get_peft_model(model, lora_config)
        
        if hasattr(lora_model.base_model, "head"):
            for p in lora_model.base_model.head.original_module.parameters():
                p.requires_grad = False
        return lora_model

    if cfg.model.uncertainty_mode == "mcdropout":
        mc_cfg = instantiate(cfg.model.mc_dropout, _convert_="all")
        mc_config = Surrogates.MCDropoutConfig(**mc_cfg)
        model = Surrogates.MCDropoutBayesOptLoRA(
            get_model_updated, x_train=x_train, y_train=y_train,
            data_processor=data_processor, dtype="float32", mc_config=mc_config
        )
    elif cfg.model.uncertainty_mode == "laplace":
        la_cfg = instantiate(cfg.model.laplace, _convert_="all")
        la_config = Surrogates.Laplace_config(**la_cfg)
        model = Surrogates.LAPEFTBayesOptLoRA(
            get_model_updated, x_train=x_train, y_train=y_train,
            data_processor=data_processor, dtype="float32", laplace_config=la_config
        )

    else:
        raise ValueError(f"Unknown uncertainty_mode: {cfg.model.uncertainty_mode}. Use 'laplace', 'mcdropout'")
    
    # BO iteration
    pbar=tqdm.trange(cfg.max_evals, position=0, colour="red", leave=True)
    entire_start=time.time()
    for t in pbar:
        # Preprocess sub_pool so that we can make predictions over it
        sampling_config={'x_center':best_x,
                         'tokenizer': tokenizer,
                         'model':model.Lora_LLM,
                         'max_length':max_length,
                         'table':pool_df,
                         'num_rand': cfg.model.acq.num_rand,
                         'n_cand':cfg.model.acq.n_cand}
        s=Search_strategies.Continuous_TR(**sampling_config)
        sub_pool=s.sampling_cands()
        dataloader = data_processor.get_dataloader(x=sub_pool["seq"].tolist(),shuffle=False)

        #Make prediction over sub_pool, get means and vars, compute the acq_fuc
        acq_vals = []
        sub_pbar = tqdm.tqdm(dataloader, position=1, colour="white",desc="[Prediction over dataset]",leave=False,)

        all_means = []
        all_vars = []

        for data in sub_pbar:
            posterior = model.posterior(data)

            all_means.append(posterior.mean.cpu())
            all_vars.append(posterior.variance.cpu())

            f_mean, f_var = posterior.mean, posterior.variance
            acq_fuc=Search_strategies.acqfunc(Search_strategies.acqfunc[cfg.model.acq.func]).value(
                **{'f_mean':f_mean, 'f_var':f_var,'best_f':best_y, 'maximize':True, 
                'gamma':1, 'random_state': int(datetime.now().timestamp())})
            acq_vals.append(acq_fuc.run())

        acq_vals = torch.cat(acq_vals, dim=0).cpu().squeeze()
        all_means = torch.cat(all_means, dim=0).squeeze()
        all_vars = torch.cat(all_vars, dim=0).squeeze()

        idx_best = torch.argmax(acq_vals).item()
        new_x = sub_pool.loc[idx_best,'seq']
        new_y = sub_pool.loc[idx_best,'labels']
        pool_df=pool_df[pool_df.seq !=new_x]
        
        # Store prediction stats
        pred_mean = all_means[idx_best].item()
        pred_std = torch.sqrt(all_vars[idx_best]).item()
        predictions_df.iloc[t, :] = [str(t), new_x, round(pred_mean, 3), round(pred_std, 6), round(new_y, 3)]

        # Initialisation during first function evaluation
        if best_y is None:
            best_y, best_x = new_y, new_x
        # Update the current best y    
        elif  new_y > best_y:
            best_y, best_x = new_y, new_x

        # Update surrogate using the new data point
        model = model.condition_on_observations(new_x,new_y)
    
        # To store the logged best f(x) over time
        X_next_ls.append(new_x)
        Lora_Head_loss_dict[t]=model.Lora_Head_loss
        Head_loss_dict[t]=model.Head_loss
        output.iloc[t, :] =[str(t),str(new_x),str(best_x),float(-new_y),float(-best_y)]
        output.to_csv(PATH_DIR.OUTPUT, index=False)
        predictions_df.to_csv(PATH_DIR.PRED_OUTPUT,index=False)
    entire_end=time.time()

@hydra.main(version_base=None, config_path='config', config_name='config')
def Ab_L3BO(cfg:DictConfig, t=0) -> None:
    print (f'Model: {cfg.based_model} | U: {cfg.model.uncertainty_mode}| seq_type: {cfg.seq_len_opt}  | Target antigen: {cfg.antigen}')
    while (t<len(cfg.seeds)):
        RUN(cfg,seed=cfg.seeds[t])
        t+=1

if __name__ == '__main__':
    Ab_L3BO()