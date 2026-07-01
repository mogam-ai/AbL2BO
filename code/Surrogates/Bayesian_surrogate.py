from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

from transformers import logging
logging.set_verbosity_error()
import torch, math, tqdm
import numpy as np
from torch import nn, optim
from laplace import Laplace
from laplace.marglik_training import marglik_training
import pandas as pd
from contextlib import nullcontext
from transformers import get_scheduler
from abc import ABC
from typing import *
import Surrogates

###############################################################################
# lapeft-bayesopt algrithm is from "A Sober Look at LLMs for Material         #
# Discovery: Are They Actually Good for Bayesian Optimization Over Molecules?"#          
# https://github.com/wiseodd/lapeft-bayesopt.git                              #
#                                                                             #
# Copyright (c) 2024 Agustinus Kristiadi (MIT License)                        #
###############################################################################

class LAPEFTBayesOpt(ABC):
    '''
    Base class for LAPEFT BayesOpt variants.

    Parameters:
    -----------
    get_net: function of None -> torch.nn.Module
        A function returning the freshly-initialized regression NN
        attached on top of the LLM feature extractor.

    llm_feature_extractor: torch.nn.Module
        The LLM feature extractor. It takes strings and outputs feature vectors.

    training_set: list of pd.Series
        Initial training data. E.g. obtained via random search.

    data_processor: DataProcessor
        Data processor to process the pandas training set.

    bnn: Laplace, optional, default=None
        When creating a new model from scratch, leave this at None.
        Use this only to update this model with a new observation during BayesOpt run.

    laplace_config: LaplaceConfig, optional, default=None
        Override configs for Laplace
    '''

    def __init__(self, get_model: Callable[[], torch.nn.Module],
                 x_train=None,y_train=None, data_processor= None,
                 bnn: Laplace = None, laplace_config= None, device: str = "cuda") -> None:
        self.get_model = get_model
        self.x_train=x_train
        self.y_train=y_train
        self.data_processor = data_processor
        self.bnn = bnn
        self.laplace_config = (laplace_config if laplace_config is not None else Surrogates.Laplace_config())
        self.device = device

        if self.bnn is None:
            self.train_model()

    def train_model(self,) -> None:
        #Train the netwok from `self.get_net` and possibly also the LLM using `self.training_set`.
        raise NotImplementedError

    def posterior(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        '''
        Given input tensors X, obtain the Laplace posterior predictive distribution
        p(g(X) | X_train, y_train), which is a Gaussian.

        Parameters:
        -----------
        input_ids: torch.Tensor
            Shape (batch_size, seq_len)

        attention_mask: torch.Tensor
            Shape (batch_size, seq_len)

        Returns:
        --------
        posterior: torch.distributions.Normal
            Where the mean and variance are (batch_size, n_tasks)
        '''
        raise NotImplementedError

    def condition_on_observations(self, xx,yy) -> LAPEFTBayesOpt:
        NotImplementedError

    @property
    def num_outputs(self) -> int:
        """The number of outputs of the model."""
        return self.data_processor.num_outputs



class LAPEFTBayesOptLoRA(LAPEFTBayesOpt):
    def __init__(self, get_model: Callable[[], torch.nn.Module],
                 x_train=None, y_train=None,
                 data_processor= None,
                 bnn: Laplace = None,
                 laplace_config= None,
                 device: str = "cuda",
                 dtype: str = "float32",):
        
        self.dtype = dtype
        self.ptdtype = {"float32": torch.float32,
                        "bfloat16": torch.bfloat16,
                        "float16": torch.float16,}[dtype]
        self.ctx = (nullcontext() if device == "cpu"
                    else torch.amp.autocast(device_type="cuda", dtype=self.ptdtype))
        
        self.enable_grad_scaler = dtype in ["float16", "bfloat16"]
        self.Lora_LLM=None
        self.Lora_Head_loss=list()
        self.Head_loss=list()
        
        super().__init__(get_model, x_train, y_train, data_processor, bnn, laplace_config, device)

    def train_model(self): 
        del self.bnn
        cfg = self.laplace_config
        train_loader = self.data_processor.get_dataloader(x=self.x_train, y=self.y_train,shuffle=True,)

        if self.laplace_config.marglik_mode == "posthoc":
            self._posthoc_laplace(train_loader)
            
        else:  # Online (Immer et al., AISTATS 2021)
            la, _, _, _ = marglik_training(
                # Ensure that the base net is re-initialized
                self.get_model().to(self.device),
                train_loader,
                likelihood="regression",
                hessian_structure=cfg.hess_factorization,
                n_epochs=cfg.n_epochs,
                backend=cfg.hessian_backend,
                optimizer_cls=optim.AdamW,
                optimizer_kwargs={"lr": cfg.lr},
                scheduler_cls=optim.lr_scheduler.CosineAnnealingLR,
                scheduler_kwargs={"T_max": cfg.n_epochs * len(train_loader)},
                marglik_frequency=cfg.online_marglik_freq,
                prior_structure=cfg.prior_prec_structure,
                sigma_noise_fixed=cfg.noise_var,
                progress_bar=True,)
            
            self.bnn = la

        # Override sigma_noise if self.noise_var is not None
        if cfg.noise_var is not None:
            self.bnn.sigma_noise = math.sqrt(cfg.noise_var)

    def posterior(self, data):
        f_mean, f_var = self.bnn(data)  # (B, 1) and (B, 1, 1)
        f_mean, f_var = f_mean.detach(), f_var.detach()
        f_var = f_var.squeeze(-1) + self.bnn.sigma_noise**2

        #return torch.distributions.Normal(f_mean, f_var)
        return torch.distributions.Normal(f_mean, torch.sqrt(f_var + 1e-6))

    def condition_on_observations(self, xx,yy):
        self.x_train.append(xx)
        self.y_train=np.vstack((self.y_train,yy))
        del self.bnn

        return LAPEFTBayesOptLoRA(
            get_model=self.get_model,
            x_train=self.x_train, y_train=self.y_train,
            data_processor=self.data_processor,
            bnn=None,  # Will be retrained
            laplace_config=self.laplace_config,
            device=self.device,
            dtype=self.dtype,)

    def _posthoc_laplace(self, train_loader):
        cfg = self.laplace_config
        model = self.get_model().to(self.device)  # Ensure that the base net is re-initialized
        model.train()
        loss_func = nn.MSELoss() # nn.MSELoss() nn.HuberLoss() nn.SmoothL1Loss(beta=2)

        # Use different hyperparams for the LoRA's and regression head's weights
        lora_params = [ p for n, p in model.named_parameters() if p.requires_grad and "lora" in n]
        head_params = [ p for n, p in model.named_parameters() if p.requires_grad and "lora" not in n]
        optimizer_lora = optim.AdamW(lora_params, lr=cfg.lr_lora, weight_decay=5e-4) # wd_lora
        optimizer_head = optim.AdamW(head_params, lr=cfg.lr, weight_decay=5e-4) #wd_head

        num_training_steps = cfg.n_epochs * len(train_loader)
        ### 
        warmup_steps = 0 #10 * len(train_loader)
        
        scheduler_lora = get_scheduler(name="linear",
                                       optimizer=optimizer_lora,
                                       num_warmup_steps=warmup_steps,
                                       num_training_steps=num_training_steps,)
        scheduler_head = get_scheduler(name="cosine",
                                       optimizer=optimizer_head,
                                       num_warmup_steps=warmup_steps,
                                       num_training_steps=num_training_steps,)
        scaler = torch.cuda.amp.GradScaler(enabled=self.enable_grad_scaler)

        # Train both LoRA's and regression head's weights
        for _ in tqdm.trange(cfg.n_epochs, position=0, leave=False, desc="[LoRA & Reg head weight]", colour='blue'):
            for batch in train_loader:
                model.train()
                labels = batch["labels"].to(self.device, non_blocking=True)
                with self.ctx:
                    outputs = model(batch)
                    loss = loss_func(outputs, labels)
                    self.Lora_Head_loss.append(round(loss.detach().item(),2))
                scaler.scale(loss).backward()

                if cfg.grad_clip != 0.0:
                    scaler.unscale_(optimizer_lora)
                    torch.nn.utils.clip_grad_norm_(lora_params, cfg.grad_clip)

                scaler.step(optimizer_lora)
                scaler.step(optimizer_head)
                scaler.update()
                scheduler_lora.step()
                scheduler_head.step()
                optimizer_lora.zero_grad(set_to_none=True)
                optimizer_head.zero_grad(set_to_none=True)
            

        # Freeze LoRA's weights
        for n, p in model.named_parameters():
            if "lora" in n:
                p.requires_grad = False

        # Continue training just the regression head for a bit (LoRA's weights are frozen)
        optimizer_head = optim.AdamW(head_params, lr=cfg.lr, weight_decay=5e-4) #wd_head
        scheduler_head = get_scheduler(name="cosine",
                                       optimizer=optimizer_head,
                                       num_warmup_steps=warmup_steps,
                                       num_training_steps=num_training_steps,)

        for _ in tqdm.trange(cfg.head_n_epochs, position=0, leave=False, desc="[Reg head weight]", colour="blue"):
            for batch in train_loader:
                model.train()
                labels = batch["labels"].to(self.device, non_blocking=True)

                with self.ctx:
                    outputs = model(batch)
                    loss = loss_func(outputs, labels)
                    self.Head_loss.append(round(loss.detach().item(),2))
                scaler.scale(loss).backward()
                scaler.step(optimizer_head)
                scaler.update()
                scheduler_head.step()
                optimizer_head.zero_grad(set_to_none=True)

        # Unfreeze LoRA's weights so that they are considered by Laplace
        for n, p in model.named_parameters():
            if "lora" in n:
                p.requires_grad = True
        model.eval()

        # Fit a Laplace approximation over both LoRA's and regression head's weights
        if cfg.subset_of_weights == "last_layer":
            self.bnn = Laplace(model,likelihood="regression",
                               subset_of_weights=cfg.subset_of_weights,
                               hessian_structure=cfg.hess_factorization,
                               sigma_noise=1 if cfg.noise_var is None else math.sqrt(cfg.noise_var),
                               last_layer_name=cfg.last_layer_name,
                               backend=cfg.hessian_backend,)
        else:
            self.bnn = Laplace(model,likelihood="regression",
                               subset_of_weights=cfg.subset_of_weights,
                               hessian_structure=cfg.hess_factorization,
                               sigma_noise=1 if cfg.noise_var is None else math.sqrt(cfg.noise_var),
                               backend=cfg.hessian_backend,)
        self.bnn.fit(train_loader)

        prior_prec_shapes = {"scalar": 1, "layerwise": self.bnn.n_layers, "diagonal": self.bnn.n_params,}
        
        if cfg.noise_var is None:
            # Tune prior precision and observation noise
            log_prior = torch.ones(prior_prec_shapes[cfg.prior_prec_structure],
                                   requires_grad=True,
                                   device=self.device,)
            log_sigma = torch.ones(1, requires_grad=True, device=self.device)
            hyper_optimizer = torch.optim.Adam([log_prior, log_sigma], lr=1e-1)

            for _ in range(cfg.posthoc_marglik_iters):
                hyper_optimizer.zero_grad()
                neg_marglik = -self.bnn.log_marginal_likelihood(log_prior.exp(), log_sigma.exp())
                neg_marglik.backward()
                hyper_optimizer.step()

            self.bnn.prior_precision = log_prior.detach().exp()
            self.bnn.sigma_noise = log_sigma.detach().exp()
        else:
            # Tune only prior precision
            init_prior_prec = torch.ones(prior_prec_shapes[cfg.prior_prec_structure], device=self.device)
            self.bnn.optimize_prior_precision(n_steps=cfg.posthoc_marglik_iters, init_prior_prec=init_prior_prec)
        self.Lora_LLM=model


class MCDropoutConfig:
    """Configuration for MC Dropout training"""
    def __init__(
        self,
        batch_size: int = 20,
        lr: float = 1e-3,
        lr_lora: float = 3e-4,
        wd: float = 0.01,
        grad_clip: float = 0.0,
        n_epochs: int = 50,
        head_n_epochs: int = 100,
        n_mc_samples: int = 30,
        **kwargs,   # important: ignores unused YAML keys safely
    ):
        self.batch_size = batch_size
        self.lr = lr
        self.lr_lora = lr_lora
        self.wd = wd
        self.grad_clip = grad_clip
        self.n_epochs = n_epochs
        self.head_n_epochs = head_n_epochs
        self.n_mc_samples = n_mc_samples

class MCDropoutBayesOptLoRA:
    def __init__(
        self,
        get_model,
        x_train=None,
        y_train=None,
        data_processor=None,
        mc_config=None,
        device="cuda",
        dtype="float32",
    ):
        self.get_model = get_model
        self.x_train = x_train
        self.y_train = y_train
        self.data_processor = data_processor
        self.mc_config = mc_config if mc_config is not None else MCDropoutConfig()
        self.device = device
        self.dtype = dtype

        self.ptdtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            }[dtype]

        self.ctx = (
            nullcontext()
            if device == "cpu"
            else torch.amp.autocast(device_type="cuda", dtype=self.ptdtype)
            )

        self.enable_grad_scaler = dtype in ["float16", "bfloat16"]
        self.model = None
        self.Lora_LLM = None
        self.Lora_Head_loss = []
        self.Head_loss = []

        self.train_model()

    def train_model(self):
        cfg = self.mc_config
        self.data_processor.batch_size = cfg.batch_size

        train_loader = self.data_processor.get_dataloader(x=self.x_train, y=self.y_train, shuffle=True)

        model = self.get_model().to(self.device)
        loss_func = nn.MSELoss()

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora" in n.lower()]

        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora" not in n.lower()]

        if len(lora_params) == 0:
            raise ValueError("No LoRA parameters found.")

        if len(head_params) == 0:
            raise ValueError("No non-LoRA trainable parameters found.")

        optimizer_lora = optim.AdamW(lora_params, lr=cfg.lr_lora, weight_decay=cfg.wd)
        optimizer_head = optim.AdamW(head_params, lr=cfg.lr, weight_decay=cfg.wd)

        num_stage1_steps = cfg.n_epochs * len(train_loader)
        warmup_steps = 0

        scheduler_lora = get_scheduler(
            name="linear",
            optimizer=optimizer_lora,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_stage1_steps,
        )

        scheduler_head = get_scheduler(
            name="cosine",
            optimizer=optimizer_head,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_stage1_steps,
        )

        scaler = torch.cuda.amp.GradScaler(enabled=self.enable_grad_scaler)

        for _ in tqdm.trange(
            cfg.n_epochs,
            position=0,
            leave=False,
            desc="[MC Dropout: LoRA & Head]",
            colour="blue",
        ):
            model.train()

            for batch in train_loader:
                labels = batch["labels"].to(self.device, non_blocking=True)

                with self.ctx:
                    outputs = model(batch)
                    outputs = outputs.view(outputs.shape[0], -1)
                    loss = loss_func(outputs, labels)
                    self.Lora_Head_loss.append(round(loss.detach().item(), 2))

                scaler.scale(loss).backward()

                if cfg.grad_clip != 0.0:
                    scaler.unscale_(optimizer_lora)
                    torch.nn.utils.clip_grad_norm_(lora_params, cfg.grad_clip)

                scaler.step(optimizer_lora)
                scaler.step(optimizer_head)
                scaler.update()

                scheduler_lora.step()
                scheduler_head.step()

                optimizer_lora.zero_grad(set_to_none=True)
                optimizer_head.zero_grad(set_to_none=True)

        for n, p in model.named_parameters():
            if "lora" in n.lower():
                p.requires_grad = False

        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora" not in n.lower()]

        optimizer_head = optim.AdamW(head_params, lr=cfg.lr, weight_decay=cfg.wd)

        num_stage2_steps = cfg.head_n_epochs * len(train_loader)

        scheduler_head = get_scheduler(
            name="cosine",
            optimizer=optimizer_head,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_stage2_steps,
            )

        for _ in tqdm.trange(cfg.head_n_epochs, position=0, leave=False, desc="[MC Dropout: Head only]", colour="blue",):
            model.train()

            for batch in train_loader:
                labels = batch["labels"].to(self.device, non_blocking=True)

                with self.ctx:
                    outputs = model(batch)
                    outputs = outputs.view(outputs.shape[0], -1)
                    loss = loss_func(outputs, labels)
                    self.Head_loss.append(round(loss.detach().item(), 2))

                scaler.scale(loss).backward()
                scaler.step(optimizer_head)
                scaler.update()
                scheduler_head.step()
                optimizer_head.zero_grad(set_to_none=True)

        self.model = model
        self.Lora_LLM = model

    def posterior(self, data):
        cfg = self.mc_config
        model = self.model

        data = {
            k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in data.items()
            if k != "labels" }

        model.eval()
        
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.train()
                
        preds = []

        with torch.no_grad():
            for _ in range(cfg.n_mc_samples):
                with self.ctx:
                    preds.append(model(data).detach())

        preds = torch.stack(preds, dim=0)

        f_mean = preds.mean(dim=0)
        f_var = preds.var(dim=0, unbiased=False)

        return torch.distributions.Normal(f_mean, torch.sqrt(f_var + 1e-6))

    def condition_on_observations(self, xx, yy):
        self.x_train.append(xx)
        self.y_train = np.vstack((self.y_train, yy))

        return MCDropoutBayesOptLoRA(
            get_model=self.get_model,
            x_train=self.x_train,
            y_train=self.y_train,
            data_processor=self.data_processor,
            mc_config=self.mc_config,
            device=self.device,
            dtype=self.dtype,
        )

    @property
    def num_outputs(self):
        return self.data_processor.num_outputs