import numpy as np
from torch import Tensor
from einops import rearrange
from typing import Any, Optional
import random, scipy, re, torch

from gpytorch.kernels import Kernel, ScaleKernel
from gpytorch.kernels.matern_kernel import MaternKernel
from gpytorch.kernels.rbf_kernel import RBFKernel
from gpytorch.constraints import Interval

###############################################################################
# TransformedCategorical algrithm is from "Think Global and Act Local:        #
# Bayesian Optimisation for Categorical and Mixed Search Spaces (ICML 38)"    #         #
# https://github.com/xingchenwan/Casmopolitan                                 #
#                                                                             #
# Copyright (c) 2022 Xingchen Wan et al. (MIT License)                        #
###############################################################################

class CategoricalOverlap(Kernel):
    has_lengthscale=True
    def __init__(self,cfg, **kwargs):
        super(CategoricalOverlap, self).__init__(has_lengthscale=True, **kwargs)

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        # First, convert one-hot to ordinal representation
        diff = x1[:, None] - x2[None, :]
        # nonzero location = different cat
        diff[torch.abs(diff) > 1e-5] = 1
        # invert, to now count same cats
        diff1 = torch.logical_not(diff).float()
        if self.ard_num_dims is not None and self.ard_num_dims > 1:
            k_cat = torch.sum(self.lengthscale * diff1, dim=-1) / torch.sum(self.lengthscale)
        else:
            # dividing by number of cat variables to keep this term in range [0,1]
            k_cat = torch.sum(diff1, dim=-1) / x1.shape[1]
        if diag:
            return torch.diag(k_cat).float()

        return k_cat.float()

class TransformedCategorical(CategoricalOverlap):
    has_lengthscale = True
    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, exp='rbf', **params):
        diff = x1[:, None] - x2[None, :]
        diff[torch.abs(diff) > 1e-5] = 1
        diff1 = torch.logical_not(diff).float()

        def rbf(d, ard):
            if ard:
                return torch.exp(torch.sum(d * self.lengthscale, dim=-1) / torch.sum(self.lengthscale))
            else:
                return torch.exp(self.lengthscale * torch.sum(d, dim=-1) / x1.shape[1])

        def mat52(d, ard):
            raise NotImplementedError

        if exp == 'rbf':
            k_cat = rbf(diff1, self.ard_num_dims is not None and self.ard_num_dims > 1)
        elif exp == 'mat52':
            k_cat = mat52(diff1, self.ard_num_dims is not None and self.ard_num_dims > 1)
        else:
            raise ValueError('Exponentiation scheme %s is not recognised!' % exp)
        if diag:
            return torch.diag(k_cat).float()
        return k_cat.float()

    def forward_one_hot(self, x1: torch.tensor, x2: torch.tensor, diag=False, last_dim_is_batch=False, exp='rbf'):
        assert not last_dim_is_batch
        assert x1.shape[-2:] == x2.shape[-2:], (x1.shape, x2.shape)

        diff = x1[:, None] - x2[None, :]
        assert diff.shape == (*x1.shape[:-2], *x2.shape[:-2], *x1.shape[-2:]), diff.shape
        diff_per_var = diff.abs().sum(dim=-1).div(2)

        def rbf(d, ard):
            if ard:
                return torch.exp(torch.sum(d * self.lengthscale, dim=-1) / torch.sum(self.lengthscale))
            else:
                return torch.exp(self.lengthscale * torch.sum(d, dim=-1) / x1.shape[1])

        def mat52(d, ard):
            raise NotImplementedError

        if exp == 'rbf':
            k_cat = rbf(diff_per_var, self.ard_num_dims is not None and self.ard_num_dims > 1)
        elif exp == 'mat52':
            k_cat = mat52(diff_per_var, self.ard_num_dims is not None and self.ard_num_dims > 1)
        else:
            raise ValueError('Exponentiation scheme %s is not recognised!' % exp)

        if diag:
            return torch.diag(k_cat).float()
        return k_cat.float()

###############################################################################
# BODi (HED) algrithm is from "Bayesian Optimization over High-Dimensional    #
# Combinatorial Spaces via Dictionary-based Embeddings (AISTATS 2023)"        #          
# https://github.com/aryandeshwal/BODi.git                                    #
###############################################################################

class DictionaryKernel(Kernel):
    has_lengthscale = False
    def __init__(self,cfg,basis_vectors: Optional[Tensor] = None,
                 similarity=True, additive: bool = False,
                 skip: bool = False,  # if true, adds binary vars to continuous group, in addition to the embedding
                 max_length=None,
                 **kwargs,):
        
        super().__init__(**kwargs)
        self.categorical_dims=list(range(max_length)) 
        num_dims=max_length
        num_basis_vectors=cfg.model.kernel.num_basis_vectors 
        
        assert len(set(self.categorical_dims)) == len(self.categorical_dims) and min(self.categorical_dims) >= 0 and max(self.categorical_dims) <= num_dims - 1
        
        if basis_vectors is None:
            basis_vectors = self.generate_random_basis_vector(
                num_basis_vectors=num_basis_vectors, input_dim=len(self.categorical_dims))

        num_cont_dims = num_dims - len(self.categorical_dims)  
        ard_num_dims = len(basis_vectors) + num_cont_dims 

        if skip:
            ard_num_dims += len(self.categorical_dims)
        
        self.base_kernel = MaternKernel(nu=2.5, ard_num_dims=ard_num_dims, lengthscale_constraint=kwargs["lengthscale_constraint"])
        self.basis_vectors = basis_vectors
        self.cont_dims = list(set(range(num_dims)).difference(set(self.categorical_dims))) #[] 
        self.similarity = similarity
        self.skip = skip
        self.additive = additive
        if additive:
            self.base_kernel = ScaleKernel(self.base_kernel)
            self.additive_binary_kernel = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=1)) 

    def generate_random_basis_vector(self,num_basis_vectors: int, input_dim: int, ncatgs=20, **tkwargs: Any):
        def runif_in_simplex(n):
            '''generates uniformly random vector in the n-simplex '''
            k = np.random.exponential(scale=1.0, size=n)
            return k / sum(k)

        fs_dict_vectors = []
        for _ in range(num_basis_vectors):
            simplex_sample = runif_in_simplex(ncatgs)
            k = (simplex_sample[:-1] * input_dim).astype(np.int32)
            k = np.append(k, input_dim - np.sum(k))
            basis_vector = torch.zeros(input_dim, **tkwargs)
            perm_idxs = torch.randperm(input_dim)
            for j in range(ncatgs):
                if k[j] == 0:
                    continue
                else:
                    basis_vector[perm_idxs[np.sum(k[:j]): np.sum(k[:j]) + k[j]]] = j
            fs_dict_vectors.append(basis_vector)
        return torch.cat([x.unsqueeze(0) for x in fs_dict_vectors])
    
    def encode_via_random_vectors(self,x: Tensor, random_basis_vectors: Tensor, similarity: bool = True):
        # x has shape n x (q) x d
        # basis_vectors has shape m x d
        # returns tensor of size n x (q) x m
        # return (x @ basis_vectors.T)/x.shape[0]

        dists = (x.unsqueeze(-3) != (random_basis_vectors.unsqueeze(-2))).transpose(-2, -3)
        return 1 - dists.to(x).float().mean(-1) if similarity else dists.to(x).float().mean(-1)

    def forward(self,x1: Tensor,x2: Tensor,diag: bool = False,last_dim_is_batch: bool = False,) -> Tensor:
        encoded_vecs = self.encode_via_random_vectors(x=x1[..., self.categorical_dims],
                                                 random_basis_vectors=self.basis_vectors.to(x1),
                                                 similarity=self.similarity,)

        x1 = torch.cat([encoded_vecs, x1[..., self.cont_dims]], axis=-1)
        encoded_vecs = self.encode_via_random_vectors(x=x2[..., self.categorical_dims],
                                                 random_basis_vectors=self.basis_vectors.to(x1),
                                                 similarity=self.similarity,)
        x2 = torch.cat([encoded_vecs, x2[..., self.cont_dims]], axis=-1)
        res = self.base_kernel.forward(x1, x2, diag=diag, last_dim_is_batch=last_dim_is_batch)
        return (res)