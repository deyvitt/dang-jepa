"""
test_sadl.py — Tests for SADL (Supply And Demand Loss).
Verifies that SADL correctly prevents representation collapse.
"""
import pytest
import torch
import numpy as np
from src.sadl import excitation, transmission, sadl_loss


class TestExcitation:
    """Tests for the excitation function F_exc."""
    
    def test_excitation_range(self):
        """F_exc should return a value in [0, 1]."""
        H = torch.randn(32, 64)
        k_exc = excitation(H)
        assert 0.0 <= k_exc.item() <= 1.0
    
    def test_excitation_collapsed(self):
        """F_exc should be low for a collapsed (constant) representation."""
        # All samples are the same
        H = torch.ones(32, 64) * 5.0
        k_exc = excitation(H)
        # Should be very low (close to 0) because there's no sample variation
        assert k_exc.item() < 0.1
    
    def test_excitation_diverse(self):
        """F_exc should be high for a diverse representation."""
        # Random, diverse samples
        H = torch.randn(32, 64) * 10.0
        k_exc = excitation(H)
        # Should be relatively high
        assert k_exc.item() > 0.3
    
    def test_excitation_batch_size_one(self):
        """F_exc should return 0 for batch size 1 (can't compute covariance)."""
        H = torch.randn(1, 64)
        k_exc = excitation(H)
        assert k_exc.item() == 0.0


class TestTransmission:
    """Tests for the transmission function F_tr."""
    
    def test_transmission_range(self):
        """F_tr should return a value in [0, 1]."""
        H = torch.randn(32, 64)
        Z = torch.randn(32, 64)
        k_tr = transmission(H, Z)
        assert 0.0 <= k_tr.item() <= 1.0
    
    def test_transmission_perfect(self):
        """F_tr should be high when H and Z are perfectly correlated."""
        H = torch.randn(32, 64)
        Z = H.clone()  # Perfect correlation
        k_tr = transmission(H, Z)
        # Should be very high
        assert k_tr.item() > 0.7
    
    def test_transmission_uncorrelated(self):
        """F_tr should be low when H and Z are uncorrelated."""
        # Use N > d to avoid spurious high canonical correlation in high dimensions
        H = torch.randn(100, 32)
        Z = torch.randn(100, 32) * 100.0  # Random, uncorrelated
        k_tr = transmission(H, Z)
        # Should be relatively low
        assert k_tr.item() < 0.6
    
    def test_transmission_batch_size_one(self):
        """F_tr should return 0 for batch size 1."""
        H = torch.randn(1, 64)
        Z = torch.randn(1, 64)
        k_tr = transmission(H, Z)
        assert k_tr.item() == 0.0


class TestSADLLoss:
    """Tests for the complete SADL loss function."""
    
    def test_sadl_zero_when_supply_meets_demand(self):
        """SADL should be 0 when supply >= demand."""
        # Create a scenario where supply is high
        H = torch.randn(32, 64) * 10.0  # High excitation
        Z = H.clone()  # High transmission (perfect correlation)
        
        loss = sadl_loss(H, Z)
        # Should be 0 or very close to 0
        assert loss.item() < 0.01
    
    def test_sadl_positive_when_supply_below_demand(self):
        """SADL should be positive when supply < demand."""
        # Create a scenario where supply is low
        H = torch.ones(32, 64) * 5.0  # Low excitation (collapsed)
        Z = torch.randn(32, 64) * 10.0  # High demand (diverse endpoint)
        
        loss = sadl_loss(H, Z)
        # Should be positive
        assert loss.item() > 0.0
    
    def test_sadl_one_sided(self):
        """SADL should be one-sided: 0 when k >= q, positive when k < q."""
        # Case 1: Supply meets demand
        H_good = torch.randn(32, 64) * 10.0
        Z_good = H_good.clone()
        loss_good = sadl_loss(H_good, Z_good)
        
        # Case 2: Supply below demand
        H_bad = torch.ones(32, 64) * 5.0
        Z_bad = torch.randn(32, 64) * 10.0
        loss_bad = sadl_loss(H_bad, Z_bad)
        
        # Good case should have lower loss than bad case
        assert loss_good.item() < loss_bad.item()
    
    def test_sadl_gradient_flow(self):
        """SADL should allow gradients to flow back to H when supply < demand."""
        # Create H with moderate variation and Z with high variation.
        # This guarantees k < q, so the penalty is active and gradients flow.
        # We avoid making H *too* constant (e.g., 1e-4 variation) because 
        # near-zero variance leads to degenerate eigenvalues in the covariance 
        # matrix, which causes NaN gradients in torch.linalg.eigvalsh. 
        # A variation of 0.1 is enough to ensure stable gradients while still 
        # being much smaller than Z's variation (10.0), guaranteeing k < q.
        H = (torch.randn(32, 64) * 0.1 + 5.0).clone().requires_grad_(True)
        Z = torch.randn(32, 64) * 10.0

        loss = sadl_loss(H, Z)
        loss.backward()

        # H should have gradients because it's below demand
        assert H.grad is not None
        assert not torch.isnan(H.grad).any()  # Ensure no NaNs
        assert H.grad.abs().sum() > 0
    
    def test_sadl_no_gradient_to_Z(self):
        """SADL should not produce gradients for Z (stop-gradient)."""
        H = torch.randn(32, 64, requires_grad=True)
        Z = torch.randn(32, 64, requires_grad=True)
        
        loss = sadl_loss(H, Z)
        loss.backward()
        
        # Z should not have gradients (it's detached inside sadl_loss)
        # Note: This test verifies the stop-gradient behavior
        # The actual implementation detaches Z inside the function
        assert Z.grad is None or Z.grad.abs().sum() == 0


class TestSADLCollapsePrevention:
    """Integration tests verifying SADL prevents collapse."""
    
    def test_sadl_penalizes_constant_encoder(self):
        """SADL should penalize an encoder that outputs constants."""
        # Simulate a collapsed encoder
        H_collapsed = torch.ones(32, 64) * 5.0
        Z_diverse = torch.randn(32, 64) * 10.0
        
        loss = sadl_loss(H_collapsed, Z_diverse)
        
        # Should produce a significant penalty
        assert loss.item() > 0.1
    
    def test_sadl_allows_diverse_encoder(self):
        """SADL should not penalize an encoder that outputs diverse samples."""
        # Simulate a healthy encoder
        H_diverse = torch.randn(32, 64) * 10.0
        Z_diverse = H_diverse.clone()
        
        loss = sadl_loss(H_diverse, Z_diverse)
        
        # Should produce minimal or no penalty
        assert loss.item() < 0.05
