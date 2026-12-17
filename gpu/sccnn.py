import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class SCCNNLayer(nn.Module):
    def __init__(self, out_plane, alpha_f=0.9, alpha_e=0.3, v_e=50.0, T=6):
        super(SCCNNLayer, self).__init__()
        self.alpha_f = alpha_f
        self.alpha_e = alpha_e
        self.v_e = v_e
        self.T = T

    def forward(self, x):
        f = 0
        #l=0
        e = self.v_e / self.alpha_e
        beta=-0.05
        y = torch.zeros_like(x)
        spikes_sum = torch.zeros_like(x)

        for _ in range(self.T):

            f = self.alpha_f * f + x

            u = f * (1 + beta)
            e = self.alpha_e * e + self.v_e * y
            
            y =torch.clamp(u-e,min=-0.5,max=0.5)+0.5
            spikes_sum = spikes_sum + y

        return spikes_sum/self.T
