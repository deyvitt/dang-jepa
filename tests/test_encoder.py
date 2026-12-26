"""
test_encoder.py — Tests for ContextEncoder and EmaTargetEncoder.
"""
import pytest
import torch
import numpy as np
from src.encoder import ContextEncoder, EmaTargetEncoder


class TestContextEncoder:
    """Tests for the ContextEncoder."""
    
    def test_encoder_output_shape(self):
        """ContextEncoder should output [B, latent_dim]."""
        encoder = ContextEncoder(input_dim=256, latent_dim=384, hidden_dim=2048)
        x = torch.randn(8, 256)
        out = encoder(x)
        assert out.shape == (8, 384)
    
    def test_encoder_different_input_dims(self):
        """ContextEncoder should work with different input dimensions."""
        for input_dim in [64, 128, 256, 512]:
            encoder = ContextEncoder(input_dim=input_dim, latent_dim=384)
            x = torch.randn(4, input_dim)
            out = encoder(x)
            assert out.shape == (4, 384)
    
    def test_encoder_gradients_flow(self):
        """Gradients should flow through ContextEncoder."""
        encoder = ContextEncoder(input_dim=256, latent_dim=384)
        x = torch.randn(8, 256, requires_grad=True)
        out = encoder(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert x.grad.abs().sum() > 0
    
    def test_encoder_invalid_input_dim(self):
        """ContextEncoder should raise error for invalid input_dim."""
        with pytest.raises(ValueError):
            ContextEncoder(input_dim=0, latent_dim=384)
    
    def test_encoder_invalid_latent_dim(self):
        """ContextEncoder should raise error for invalid latent_dim."""
        with pytest.raises(ValueError):
            ContextEncoder(input_dim=256, latent_dim=0)


class TestEmaTargetEncoder:
    """Tests for the EmaTargetEncoder."""
    
    def test_target_encoder_output_shape(self):
        """EmaTargetEncoder should output [B, latent_dim]."""
        context_encoder = ContextEncoder(input_dim=256, latent_dim=384)
        target_encoder = EmaTargetEncoder(context_encoder)
        x = torch.randn(8, 256)
        out = target_encoder(x)
        assert out.shape == (8, 384)
    
    def test_target_encoder_no_gradients(self):
        """EmaTargetEncoder should not allow gradients."""
        context_encoder = ContextEncoder(input_dim=256, latent_dim=384)
        target_encoder = EmaTargetEncoder(context_encoder)
        
        # All parameters should have requires_grad=False
        for param in target_encoder.parameters():
            assert not param.requires_grad
    
    def test_target_encoder_ema_step(self):
        """EMA step should update target encoder parameters."""
        context_encoder = ContextEncoder(input_dim=256, latent_dim=384)
        target_encoder = EmaTargetEncoder(context_encoder, tau_start=0.9, tau_end=1.0)
        
        # Get initial target parameters
        initial_params = [p.clone() for p in target_encoder.parameters()]
        
        # Modify context encoder parameters
        with torch.no_grad():
            for p in context_encoder.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        
        # Perform EMA step
        target_encoder.step(context_encoder, progress=0.5)
        
        # Target parameters should have changed
        for initial_p, target_p in zip(initial_params, target_encoder.parameters()):
            assert not torch.allclose(initial_p, target_p)
    
    def test_target_encoder_tau_ramps(self):
        """EMA tau should ramp from tau_start to tau_end."""
        context_encoder = ContextEncoder(input_dim=256, latent_dim=384)
        target_encoder = EmaTargetEncoder(context_encoder, tau_start=0.9, tau_end=1.0)
        
        # At progress=0, tau should be tau_start
        target_encoder.step(context_encoder, progress=0.0)
        assert target_encoder.tau == 0.9
        
        # At progress=1, tau should be tau_end
        target_encoder.step(context_encoder, progress=1.0)
        assert target_encoder.tau == 1.0
        
        # At progress=0.5, tau should be in between
        target_encoder.step(context_encoder, progress=0.5)
        assert 0.9 < target_encoder.tau < 1.0
    
    def test_target_encoder_reset(self):
        """reset_from should re-sync target encoder to context encoder."""
        context_encoder = ContextEncoder(input_dim=256, latent_dim=384)
        target_encoder = EmaTargetEncoder(context_encoder)
        
        # Modify context encoder
        with torch.no_grad():
            for p in context_encoder.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        
        # Reset target encoder
        target_encoder.reset_from(context_encoder)
        
        # Target encoder should match context encoder
        for ctx_p, tgt_p in zip(context_encoder.parameters(), target_encoder.parameters()):
            assert torch.allclose(ctx_p, tgt_p)
