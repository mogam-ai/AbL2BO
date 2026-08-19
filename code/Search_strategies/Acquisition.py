import  torch, gpytorch
import numpy as np
from copy import deepcopy

class thompson_sampling_llm():
    def __init__(self,f_mean: torch.Tensor, f_var: torch.Tensor, 
                 best_f: float, random_state: int, gamma: float = 1.0, maximize =True):
        self.f_mean=f_mean
        self.f_var=f_var
        self.random_state=random_state
        self.gamma=gamma
    
    def run(self,):
        device = self.f_mean.device
        if self.random_state is not None:
            generator = torch.Generator(device=device).manual_seed(self.random_state)
        else:
            generator = None
        acqf_y=self.f_mean + self.gamma * self.f_var.sqrt() * torch.randn(*self.f_mean.shape, device=device, generator=generator)
        return (acqf_y)

class thompson_sampling_gp():
    def __init__(self,X_cand=None, gp=None, x_center=None, batch_size=1):
        self.X_cand=X_cand
        self.gp=gp
        self.x_center=x_center
        self.batch_size=batch_size
        self.max_cholesky_size=2000

    def run(self,):
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(self.max_cholesky_size):
            X_cand_torch = torch.tensor(self.X_cand, dtype=torch.float32).to("cuda")
            y_cand = self.gp.likelihood(self.gp(X_cand_torch)).sample(torch.Size([self.batch_size])).t().cpu().detach().numpy()
        
        # Select the best candidates
        X_next = np.ones((self.batch_size, self.x_center.shape[0]))
        y_next = np.ones((self.batch_size, 1))
        for i in range(self.batch_size):
            indbest = np.argmin(y_cand[:, i])
            X_next[i, :] = deepcopy(self.X_cand[indbest, :])
            y_next[i, :] = deepcopy(y_cand[indbest, i])
        return X_next.astype('int32').tolist(), y_next