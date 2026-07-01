import torch
from typing import Optional
from einops import rearrange
import numpy as np
import pandas as pd

from gpytorch.constraints import Interval
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.models import ExactGP
from botorch.fit import fit_gpytorch_mll
import Surrogates

class GP(ExactGP):
    def __init__(self, train_x, train_y, likelihood,
                 outputscale_constraint=None, ard_dims=None, kern=None, MeanMod=ConstantMean, cat_dims=None,
                 batch_shape=torch.Size(),):
        super(GP, self).__init__(train_x, train_y, likelihood)

        self.dim = train_x.shape[1]
        self.ard_dims = ard_dims
        self.cat_dims = cat_dims
        self.mean_module = MeanMod(batch_shape=batch_shape)
        self.covar_module = ScaleKernel(kern, outputscale_constraint=outputscale_constraint, batch_shape=batch_shape)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)

def train_gp(train_x, train_y, use_ard=None, n_training_steps:int=None,
             hypers:Optional[dict]={},
             cfg: Optional[dict]=None, p_log=None,max_length=None): 
    
    assert train_x.ndim == 2
    assert train_y.ndim == 1
    assert train_x.shape[0] == train_y.shape[0]

    # Create hyper parameter bounds
    outputscale_constraint = Interval(0.5, 5.)

    noise_variance=float(cfg.model.gp.noise_variance)
    if noise_variance is None:
        noise_variance = 0.005
        noise_constraint = Interval(1e-6, 0.1)
    else:
        if np.abs(noise_variance) < 1e-6:
            noise_variance = 0.05
            noise_constraint = Interval(1e-6, 0.1)
        else:
            noise_constraint = Interval(0.99 * noise_variance, 1.01 * noise_variance)

    if use_ard:
        lengthscale_constraint = Interval(0.01, 0.5)
    else:
        lengthscale_constraint = Interval(0.01, 2.5) 

    # Define Kernels:
    ard_dims = train_x.shape[1] if use_ard else None
    kwargs = {'lengthscale_constraint':lengthscale_constraint, 'ard_num_dims': ard_dims,'max_length':max_length}
    tkwargs = {'dtype': torch.float64, 'device': train_x.device}

    if cfg.model.kernel.type =='ssk':
        from gauche.kernels.string_kernels.sskkernel import SubsequenceStringKernel,build_one_hot
        alphabet=list('ACDEFGHIKLMNPQRSTVWY')
        embds, index = build_one_hot(alphabet)
        embds = embds.to(**tkwargs)
        
        kernel=SubsequenceStringKernel(embds, index, alphabet, max_length,**tkwargs)
        
    else:
        kernel=Surrogates.kernel_type(Surrogates.kernel_type[cfg.model.kernel.type]).value(cfg,**kwargs)
    likelihood = GaussianLikelihood(noise_constraint=noise_constraint).to(**tkwargs)
    model = GP(train_x=train_x, train_y=train_y,
               likelihood=likelihood,
               kern=kernel,
               outputscale_constraint=outputscale_constraint,
               ard_dims=ard_dims,).to(**tkwargs)
    
    
    if cfg.model.kernel.type in ['co','tco']: # Find optimal model hyperparameters (has_lengthscale true)
        model.train()
        likelihood.train()

        if hypers:  # Initialize model hypers
            model.load_state_dict(hypers)
        else:
            hypers = {}
            hypers["covar_module.outputscale"] = 1.0
            hypers["covar_module.base_kernel.lengthscale"] = np.sqrt(0.01 * 0.5)
            hypers["likelihood.noise"] = noise_variance if noise_variance is not None else 0.005
            model.initialize(**hypers)

        # Use the adam optimizer, includes GaussianLikelihood parameters
        optimizer = torch.optim.Adam([{"params": model.parameters()}], lr=0.03)

        # "Loss" for GPs - the marginal log likelihood
        mll = ExactMarginalLogLikelihood(likelihood=likelihood, model=model)
        gp_para=[]
        for i in range(n_training_steps):
            optimizer.zero_grad()
            output = model(train_x, )
            # Set our loss as the negative log GP marginal likelihood. Calc loss and backprop gradients
            loss = -mll(output, train_y).float() 
            loss.backward()

            if i % 10 == 0:
                lengthscale_posi=model.covar_module.base_kernel.lengthscale.flatten().cpu().detach().numpy()
                gp_para.append([f'{i+10:d}/{n_training_steps:d}', 
                                f'{loss.item():.3f}', 
                                f'{list(np.around(lengthscale_posi,3))}',
                                f'{model.likelihood.noise.item():.9f}'])
            optimizer.step() 
        gp_log=pd.DataFrame(gp_para,columns=['iter','loss', 'squared lengthscale','noise variance'])
        gp_log=gp_log.astype({'iter':str,'loss':'float64', 'squared lengthscale':str,'noise variance':'float64'})
    
    elif cfg.model.kernel.type in ['hed']:
        mll = ExactMarginalLogLikelihood(model=model, likelihood=model.likelihood)
        fit_gpytorch_mll(mll)
        gp_log=None
        
    elif cfg.model.kernel.type in ['ssk']:
        mll = ExactMarginalLogLikelihood(model=model, likelihood=model.likelihood)
        mll.model.covar_module.base_kernel.raw_order_coefs.requires_grad = False
        mll.model.covar_module.base_kernel.raw_match_decay.requires_grad = False
        mll.model.covar_module.base_kernel.raw_gap_decay.requires_grad = False
        gp_log=None
    # Switch to eval mode
    model.eval()
    likelihood.eval()
    return (model,gp_log)