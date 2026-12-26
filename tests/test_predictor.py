"""
test_predictor.py — Tests for the Predictor.
"""
import pytest
import torch
import numpy as np
from src.predictor import Predictor


class TestPredictor:
    """Tests for the Predictor."""
    
    def test_predictor_output_shape(self):
        """Predictor should output [B, latent_dim]."""
        predictor = Predictor(latent_dim=384, z_dim=192, hidden_dim=2048)
        s_x = torch.randn(8, 384)
        z = torch.randn(8, 192)
        out = predictor(s_x, z)
        assert out.shape == (8, 384)
    
    def test_predictor_without_z(self):
        """Predictor should work without z (z=None)."""
        predictor = Predictor(latent_dim=384, z_dim=192, hidden_dim=2048)
        s_x = torch.randn(8, 384)
        out = predictor(s_x, z=None)
        assert out.shape == (8, 384)
    
    def test_predictor_with_z_dim_zero(self):
        """Predictor should work with z_dim=0 (no conditioning)."""
        predictor = Predictor(latent_dim=384, z_dim=0, hidden_dim=2048)
        s_x = torch.randn(8, 384)
        out = predictor(s_x, z=None)
        assert out.shape == (8, 384)
    
    def test_predictor_residual_connection(self):
        """Predictor should have a residual connection (output ≈ s_x + delta)."""
        predictor = Predictor(latent_dim=384, z_dim=192, hidden_dim=2048)
        s_x = torch.randn(8, 384)
        z = torch.randn(8, 192)
        
        # Initialize predictor weights to near-zero
        with torch.no_grad():
            for param in predictor.parameters():
                param.mul_(0.01)
        
        out = predictor(s_x, z)
        
        # Output should be close to s_x (residual connection)
        # The delta should be small
        delta = out - s_x
        assert delta.abs().mean() < 1.0
    
    def test_predictor_gradients_flow(self):
        """Gradients should flow through Predictor."""
        predictor = Predictor(latent_dim=384, z_dim=192, hidden_dim=2048)
        s_x = torch.randn(8, 384, requires_grad=True)
        z = torch.randn(8, 192, requires_grad=True)
        
        out = predictor(s_x, z)
        loss = out.sum()
        loss.backward()
        
        assert s_x.grad is not None
        assert z.grad is not None
        assert s_x.grad.abs().sum() > 0
        assert z.grad.abs().sum() > 0
    
    def test_predictor_different_z_dims(self):
        """Predictor should work with different z_dim values."""
        for z_dim in [0, 64, 128, 192, 256]:
            predictor = Predictor(latent_dim=384, z_dim=z_dim, hidden_dim=2048)
            s_x = torch.randn(4, 384)
            z = torch.randn(4, z_dim) if z_dim > 0 else None
            out = predictor(s_x, z)
            assert out.shape == (4, 384)
    
    def test_predictor_invalid_latent_dim(self):
        """Predictor should raise error for invalid latent_dim."""
        with pytest.raises(ValueError):
            Predictor(latent_dim=0, z_dim=192)
    
    def test_predictor_invalid_z_dim(self):
        """Predictor should raise error for negative z_dim."""
        with pytest.raises(ValueError):
            Predictor(latent_dim=384, z_dim=-1)
