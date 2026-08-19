import Surrogates
from random import sample
import numpy as np
import pandas as pd
from copy import deepcopy

def table_random(table=None,n_cand=None):
    subset=table.sample(n=n_cand, replace=False)
    subset.reset_index(drop=True, inplace=True)
    return(subset)

class Continuous_TR():
    def __init__(self,x_center=None,tokenizer=None, model=None,table=None, num_rand=0,n_cand=1000,max_length=None):
        self.x_center=x_center
        self.tokenizer=tokenizer
        self.model=model
        self.table=table
        self.num_rand=num_rand
        self.n_cand=n_cand
        self.max_length=max_length

    def sampling_cands(self,):
        embed=np.zeros((0,768))         
        dist_ls=[]
        num_Eu=(self.n_cand)-self.num_rand
        if self.table.shape[0] < 25000:
            subset=self.table
        else:
            subset=table_random(table=self.table,n_cand=num_Eu*5)

        data_processor=Surrogates.DataProcessor(self.tokenizer,**{'max_length': self.max_length, 'batch_size': 60})
        dataloader = data_processor.get_dataloader(x=[self.x_center]+subset['seq'].tolist(), shuffle=False)
        for data in dataloader:
            embed=np.vstack((embed,self.model.embedding_extractor(data).detach().cpu().numpy()))
        x_center_embed=embed[0]
        x_sampling_embed=embed[1:]

        for i in range(len(x_sampling_embed)):
            xi=x_sampling_embed[i,:]
            euclidean_d=np.linalg.norm(xi-x_center_embed, ord=2)
            dist_ls.append(euclidean_d)
        subset['Eu']=dist_ls
        subset=subset.sort_values(by='Eu',ascending=True).reset_index(drop=True)
        Eu_df=subset.loc[:num_Eu-1].copy()
        
        if self.num_rand == 0:
            candidate_df=Eu_df
        else:
            Ran_df=self.table.sample(n=self.num_rand, replace=False).copy()
            candidate_df=pd.concat([Eu_df,Ran_df]).reset_index(drop=True)
        return (candidate_df)