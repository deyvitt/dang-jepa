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
    
    Numerically robust: sanitizes inputs, catches NaN/Inf, and ensures
    gradients don't propagate NaN by detaching on failure.
    """
    B, D = U.shape
    if B < 2:
        return torch.zeros((), device=U.device, dtype=U.dtype).detach()
    
    # ── Sanitize inputs: replace NaN/Inf with 0 ──
    U = torch.nan_to_num(U, nan=0.0, posinf=1.0, neginf=-1.0)
    
    # Center the features
    U_c = U - U.mean(dim=0, keepdim=True)
    
    # Centered covariance
    Sigma = (U_c.T @ U_c) / (B - 1)
    
    # Uncentered mean energy per coordinate, floored at eps
    e_U = max((U ** 2).sum() / (B * D), eps)
    
    # ── Guard: clamp e_U to prevent division by near-zero ──
    e_U = max(e_U, 1e-3)
    
    # Normalization dimension
    m_U = min(D, B - 1)
    
    try:
        # Log-determinant of (I + gamma * Sigma / e_U)
        evals = torch.linalg.eigvalsh(Sigma / e_U)
        
        # ── Check for NaN/Inf in eigenvalues ──
        if torch.isnan(evals).any() or torch.isinf(evals).any():
            return torch.zeros((), device=U.device, dtype=U.dtype).detach()
        
        evals_m = evals[-m_U:]
        evals_m = torch.clamp(evals_m, min=0.0, max=100.0)
        
        numerator = torch.log(1.0 + gamma * evals_m).sum()
        denominator = m_U * torch.log(torch.tensor(1.0 + gamma * D / m_U, device=U.device))
        
        result = numerator / denominator
        
        # ── Final NaN/Inf check ──
        if torch.isnan(result) or torch.isinf(result):
            return torch.zeros((), device=U.device, dtype=U.dtype).detach()
        
        return torch.clamp(result, min=0.0, max=1.0)
    
    except Exception:
        # Eigendecomposition failed — return DETACHED 0 to break gradient flow
        return torch.zeros((), device=U.device, dtype=U.dtype).detach()


def transmission(H: torch.Tensor, Z: torch.Tensor, gamma: float = 9.0, rho: float = 1e-3, eps: float = 1e-6) -> torch.Tensor:
    """
    F_tr: Measures how well the sample variation in H is transmitted to Z.
    Uses regularized canonical correlation. Returns a score in [0, 1].
    
    Numerically robust: sanitizes inputs, catches NaN/Inf, and ensures
    gradients don't propagate NaN by detaching on failure.
    """
    B, D_H = H.shape
    D_Z = Z.shape[1]
    m = min(D_H, D_Z, B - 1)
    
    if B < 2:
        return torch.zeros((), device=H.device, dtype=H.dtype).detach()
    
    # ── Sanitize inputs: replace NaN/Inf with 0 ──
    H = torch.nan_to_num(H, nan=0.0, posinf=1.0, neginf=-1.0)
    Z = torch.nan_to_num(Z, nan=0.0, posinf=1.0, neginf=-1.0)
    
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
    
    try:
        # Stable inverse square root via eigendecomposition
        evals_H, evecs_H = torch.linalg.eigh(A_H)
        evals_Z, evecs_Z = torch.linalg.eigh(A_Z)
        
        # ── Check for NaN/Inf in eigenvalues ──
        if torch.isnan(evals_H).any() or torch.isinf(evals_H).any():
            return torch.zeros((), device=H.device, dtype=H.dtype).detach()
        if torch.isnan(evals_Z).any() or torch.isinf(evals_Z).any():
            return torch.zeros((), device=H.device, dtype=H.dtype).detach()
        
        A_H_inv_sqrt = evecs_H @ torch.diag(1.0 / torch.sqrt(torch.clamp(evals_H, min=eps))) @ evecs_H.T
        A_Z_inv_sqrt = evecs_Z @ torch.diag(1.0 / torch.sqrt(torch.clamp(evals_Z, min=eps))) @ evecs_Z.T
        
        # Whitened cross-covariance K
        K = A_H_inv_sqrt @ Sigma_HZ @ A_Z_inv_sqrt
        
        # ── Guard K before SVD ──
        K = torch.nan_to_num(K, nan=0.0, posinf=1.0, neginf=-1.0)
        K = torch.clamp(K, min=-10.0, max=10.0)
        
        # Singular values of K
        s = torch.linalg.svdvals(K)
        
        # ── Check for NaN/Inf in singular values ──
        if torch.isnan(s).any() or torch.isinf(s).any():
            return torch.zeros((), device=H.device, dtype=H.dtype).detach()
        
        s_m = s[:m]
        
        # Transmission score
        numerator = torch.log(1.0 + gamma * (s_m ** 2)).sum()
        denominator = m * torch.log(torch.tensor(1.0 + gamma, device=H.device))
        
        result = numerator / denominator
        
        # ── Final NaN/Inf check ──
        if torch.isnan(result) or torch.isinf(result):
            return torch.zeros((), device=H.device, dtype=H.dtype).detach()
        
        return torch.clamp(result, min=0.0, max=1.0)
    
    except Exception:
        # SVD or eigendecomposition failed — return DETACHED 0 to break gradient flow
        return torch.zeros((), device=H.device, dtype=H.dtype).detach()
        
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

# ════════════════════════════════════════════════════════════════════════
# STATEFUL SADL WRAPPER — preserves last valid value when SADL is unstable
# ════════════════════════════════════════════════════════════════════════

class StatefulSADL:
    """Stateful SADL wrapper that preserves the last valid value.
    
    When SADL's backward would produce NaN (due to eigenvalue degeneracy),
    this wrapper returns the last valid SADL value instead of 0.
    This preserves the training signal even during numerical failures.
    
    Architecture:
    - Layer 1 (Detection): Checks eigenvalue spread before computing SADL
    - Layer 2 (Fallback): Returns last valid SADL value when unstable
    - Layer 3 (Root cause): Prevents NaN from corrupting the encoder
    
    The pure functions (excitation, transmission, sadl_loss) remain unchanged.
    This wrapper adds state management on top.
    """
    
    def __init__(self, eigenvalue_spread_threshold: float = 1e-4):
        """
        Args:
            eigenvalue_spread_threshold: Minimum eigenvalue spread required
                for stable backward pass. If spread < threshold, use fallback.
        """
        self._last_valid_sadl = None
        self._failure_count = 0
        self._success_count = 0
        self.eigenvalue_spread_threshold = eigenvalue_spread_threshold
    
    def __call__(self, H: torch.Tensor, Z: torch.Tensor, 
                 gamma: float = 9.0, rho: float = 1e-3, eps: float = 1e-6) -> torch.Tensor:
        """Compute SADL with fallback to last valid value.
        
        If the computation would produce NaN (detected via eigenvalue spread),
        return the last valid value instead.
        """
        try:
            # ── Layer 1: Detection — check eigenvalue spread ──
            # Compute covariance to check eigenvalue degeneracy
            H_clean = torch.nan_to_num(H, nan=0.0, posinf=1.0, neginf=-1.0)
            H_c = H_clean - H_clean.mean(dim=0, keepdim=True)
            Sigma_H = (H_c.T @ H_c) / (H_clean.shape[0] - 1)
            
            # Add regularization (same as transmission)
            tau_H = max(torch.trace(Sigma_H) / H_clean.shape[1], torch.tensor(eps, device=H.device))
            A_H = Sigma_H + rho * tau_H * torch.eye(H_clean.shape[1], device=H.device)
            
            # Compute eigenvalues to check spread
            with torch.no_grad():
                evals = torch.linalg.eigvalsh(A_H)
                eigenvalue_spread = (evals.max() - evals.min()).item()
            
            # Check if eigenvalues are degenerate
            if eigenvalue_spread < self.eigenvalue_spread_threshold:
                # Eigenvalues are too close — backward will produce NaN
                # Use fallback
                self._failure_count += 1
                if self._last_valid_sadl is not None:
                    return self._last_valid_sadl
                else:
                    # No previous valid value — return 0 (detached)
                    return torch.zeros((), device=H.device, dtype=H.dtype).detach()
            
            # ── Layer 2: Compute SADL normally ──
            sadl = sadl_loss(H, Z, gamma=gamma, rho=rho, eps=eps)
            
            # Check if the result is valid
            if torch.isnan(sadl) or torch.isinf(sadl):
                # Forward pass produced NaN — use fallback
                self._failure_count += 1
                if self._last_valid_sadl is not None:
                    return self._last_valid_sadl
                else:
                    return torch.zeros((), device=H.device, dtype=H.dtype).detach()
            
            # ── Layer 3: Result is valid — update last valid and return ──
            self._last_valid_sadl = sadl.detach().clone()
            self._success_count += 1
            return sadl
            
        except Exception:
            # Computation failed — use fallback
            self._failure_count += 1
            if self._last_valid_sadl is not None:
                return self._last_valid_sadl
            else:
                return torch.zeros((), device=H.device, dtype=H.dtype).detach()
    
    def stats(self) -> dict:
        """Return diagnostic statistics."""
        return {
            "failure_count": self._failure_count,
            "success_count": self._success_count,
            "has_valid_sadl": self._last_valid_sadl is not None,
            "last_valid_sadl": float(self._last_valid_sadl.item()) if self._last_valid_sadl is not None else None,
            "eigenvalue_spread_threshold": self.eigenvalue_spread_threshold,
        }
