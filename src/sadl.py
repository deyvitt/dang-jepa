# src/sadl.py — Supply And Demand Loss (SADL)
# Adaptive guardrail that punishes the encoder when embeddings collapse.
# Reference: Sun et al., "SADL: Supply And Demand Loss for Preventing Representation Collapse in JEPA"

from __future__ import annotations
import torch

def excitation(U: torch.Tensor, gamma: float = 9.0, eps: float = 1e-6) -> torch.Tensor:
    """
    F_exc: Measures sample-dependent variation in U.
    Penalizes both a large shared mean and spectral concentration.
    Returns a score in [0, 1].
    """
    B, D = U.shape
    if B < 2:
        return torch.zeros((), device=U.device, dtype=U.dtype)
    
    # Center the features
    U_c = U - U.mean(dim=0, keepdim=True)
    
    # Centered covariance
    Sigma = (U_c.T @ U_c) / (B - 1)
    
    # Uncentered mean energy per coordinate, floored at eps
    e_U = max((U ** 2).sum() / (B * D), eps)
    
    # Normalization dimension
    m_U = min(D, B - 1)
    
    # Log-determinant of (I + gamma * Sigma / e_U)
    # We use eigvalsh for numerical stability on symmetric matrices
    evals = torch.linalg.eigvalsh(Sigma / e_U)
    # Only consider the top m_U eigenvalues (the rest are effectively 0 due to rank)
    evals_m = evals[-m_U:] 
    
    numerator = torch.log(1.0 + gamma * evals_m).sum()
    denominator = m_U * torch.log(torch.tensor(1.0 + gamma * D / m_U, device=U.device))
    
    return numerator / denominator


def transmission(H: torch.Tensor, Z: torch.Tensor, gamma: float = 9.0, rho: float = 1e-3, eps: float = 1e-6) -> torch.Tensor:
    """
    F_tr: Measures how well the sample variation in H is transmitted to Z.
    Uses regularized canonical correlation. Returns a score in [0, 1].
    """
    B, D_H = H.shape
    D_Z = Z.shape[1]
    m = min(D_H, D_Z, B - 1)
    
    if B < 2:
        return torch.zeros((), device=H.device, dtype=H.dtype)
    
    # Center the features
    H_c = H - H.mean(dim=0, keepdim=True)
    Z_c = Z - Z.mean(dim=0, keepdim=True)
    
    # Covariances
    Sigma_H = (H_c.T @ H_c) / (B - 1)
    Sigma_Z = (Z_c.T @ Z_c) / (B - 1)
    Sigma_HZ = (H_c.T @ Z_c) / (B - 1)
    
    # Relative ridge scales
    tau_H = max(torch.trace(Sigma_H) / D_H, torch.tensor(eps, device=H.device))
    tau_Z = max(torch.trace(Sigma_Z) / D_Z, torch.tensor(eps, device=Z.device))
    
    # Regularized covariances
    A_H = Sigma_H + rho * tau_H * torch.eye(D_H, device=H.device)
    A_Z = Sigma_Z + rho * tau_Z * torch.eye(D_Z, device=Z.device)
    
    # Stable inverse square root via eigendecomposition
    evals_H, evecs_H = torch.linalg.eigh(A_H)
    evals_Z, evecs_Z = torch.linalg.eigh(A_Z)
    
    A_H_inv_sqrt = evecs_H @ torch.diag(1.0 / torch.sqrt(torch.clamp(evals_H, min=eps))) @ evecs_H.T
    A_Z_inv_sqrt = evecs_Z @ torch.diag(1.0 / torch.sqrt(torch.clamp(evals_Z, min=eps))) @ evecs_Z.T
    
    # Whitened cross-covariance K
    K = A_H_inv_sqrt @ Sigma_HZ @ A_Z_inv_sqrt
    
    # Singular values of K (regularized canonical correlations)
    s = torch.linalg.svdvals(K)
    s_m = s[:m]
    
    # Transmission score
    numerator = torch.log(1.0 + gamma * (s_m ** 2)).sum()
    denominator = m * torch.log(torch.tensor(1.0 + gamma, device=H.device))
    
    return numerator / denominator


def sadl_loss(H: torch.Tensor, Z: torch.Tensor, gamma: float = 9.0, rho: float = 1e-3, eps: float = 1e-6) -> torch.Tensor:
    """
    SADL: Supply And Demand Loss.
    Adds a one-sided penalty on H only when its supply capacity (k) falls short 
    of the demand capacity (q) of the endpoint Z.
    """
    # 1. Supply capacity: minimum of excitation and transmission
    k_exc = excitation(H, gamma=gamma, eps=eps)
    k_tr = transmission(H, Z, gamma=gamma, rho=rho, eps=eps)
    k = torch.minimum(k_exc, k_tr)
    
    # 2. Demand capacity: For MVP, we use the excitation of the detached target Z.
    # This perfectly captures "how much variation the endpoint currently has".
    # (The full paper uses q = sqrt(q_reg * q_exc), but q_exc of Z is a robust, 
    # zero-overhead proxy that avoids complex D(0) caching for the MVP).
    q = excitation(Z.detach(), gamma=gamma, eps=eps)
    
    # 3. One-sided penalty: S = [log((q + eps) / (k + eps))]_+ ^ 2
    ratio = (q + eps) / (k + eps)
    log_ratio = torch.log(ratio)
    penalty = torch.clamp(log_ratio, min=0.0) ** 2
    
    return penalty
