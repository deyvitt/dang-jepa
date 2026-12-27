"""
test_learned_probe_encoder.py — Tests for LearnedProbeEncoder and WindowedLearnedProbeEncoder.
"""
import pytest
import torch
import numpy as np
from src.probe_encoder import (
    LearnedProbeEncoder,
    WindowedLearnedProbeEncoder,
    TOOL_CLASSES,
    PRIOR_ACTION_CLASSES,
)


class MockProbe:
    """Mock AttackerProbe for testing."""
    def __init__(self, src_ip: str, features: dict):
        self.src_ip = src_ip
        self.features = features


class TestLearnedProbeEncoder:
    """Tests for the base LearnedProbeEncoder."""
    
    def test_encoder_output_shape(self):
        """Encoder should output [output_dim] vector."""
        encoder = LearnedProbeEncoder(output_dim=256)
        window = [
            {"tool_class": "sqli_exploit", "is_attacker_suspected": True},
            {"tool_class": "xss", "is_attacker_suspected": False},
        ]
        out = encoder(window)
        assert out.shape == (256,)
    
    def test_encoder_empty_window(self):
        """Encoder should return zeros for empty window."""
        encoder = LearnedProbeEncoder(output_dim=256)
        out = encoder([])
        assert out.shape == (256,)
        assert torch.allclose(out, torch.zeros(256))
    
    def test_encoder_window_trimming(self):
        """Encoder should trim window to window_size."""
        encoder = LearnedProbeEncoder(output_dim=256, window_size=3)
        window = [
            {"tool_class": "sqli_exploit"} for _ in range(10)
        ]
        out = encoder(window)
        assert out.shape == (256,)
    
    def test_encoder_different_output_dims(self):
        """Encoder should work with different output_dim values."""
        for dim in [128, 256, 512]:
            encoder = LearnedProbeEncoder(output_dim=dim)
            window = [{"tool_class": "sqli_exploit"}]
            out = encoder(window)
            assert out.shape == (dim,)
    
    def test_encoder_gradients_disabled_in_eval(self):
        """Encoder in eval mode with no_grad should not track gradients."""
        encoder = LearnedProbeEncoder(output_dim=256)
        encoder.eval()
        window = [{"tool_class": "sqli_exploit"}]
        with torch.no_grad():
            out = encoder(window)
        assert not out.requires_grad

class TestWindowedLearnedProbeEncoder:
    """Tests for the WindowedLearnedProbeEncoder wrapper."""
    
    def test_wrapper_output_shape(self):
        """Wrapper should output [output_dim] numpy array."""
        wrapper = WindowedLearnedProbeEncoder(output_dim=256)
        probe = MockProbe(
            src_ip="10.0.0.1",
            features={"tool_class": "sqli_exploit", "is_attacker_suspected": True},
        )
        out = wrapper(probe)
        assert isinstance(out, np.ndarray)
        assert out.shape == (256,)
        assert out.dtype == np.float32
    
    def test_wrapper_per_src_ip_windows(self):
        """Wrapper should maintain separate windows per src_ip."""
        wrapper = WindowedLearnedProbeEncoder(output_dim=256, window_size=3)
        
        # Probe from IP 1
        probe1 = MockProbe(
            src_ip="10.0.0.1",
            features={"tool_class": "sqli_exploit"},
        )
        out1 = wrapper(probe1)
        
        # Probe from IP 2
        probe2 = MockProbe(
            src_ip="10.0.0.2",
            features={"tool_class": "xss"},
        )
        out2 = wrapper(probe2)
        
        # Outputs should be different (different windows)
        assert not np.allclose(out1, out2)
        
        # Windows should be separate
        assert "10.0.0.1" in wrapper._windows
        assert "10.0.0.2" in wrapper._windows
        assert len(wrapper._windows["10.0.0.1"]) == 1
        assert len(wrapper._windows["10.0.0.2"]) == 1
    
    def test_wrapper_window_trimming(self):
        """Wrapper should trim window to window_size."""
        wrapper = WindowedLearnedProbeEncoder(output_dim=256, window_size=3)
        
        # Send 5 probes from same IP
        for i in range(5):
            probe = MockProbe(
                src_ip="10.0.0.1",
                features={"tool_class": f"tool_{i}"},
            )
            wrapper(probe)
        
        # Window should be trimmed to 3
        assert len(wrapper._windows["10.0.0.1"]) == 3
    
    def test_wrapper_reset_all(self):
        """Wrapper reset() should clear all windows."""
        wrapper = WindowedLearnedProbeEncoder(output_dim=256)
        
        probe1 = MockProbe(src_ip="10.0.0.1", features={"tool_class": "sqli_exploit"})
        probe2 = MockProbe(src_ip="10.0.0.2", features={"tool_class": "xss"})
        
        wrapper(probe1)
        wrapper(probe2)
        
        assert len(wrapper._windows) == 2
        
        wrapper.reset()
        
        assert len(wrapper._windows) == 0
    
    def test_wrapper_reset_specific(self):
        """Wrapper reset(src_ip) should clear only that window."""
        wrapper = WindowedLearnedProbeEncoder(output_dim=256)
        
        probe1 = MockProbe(src_ip="10.0.0.1", features={"tool_class": "sqli_exploit"})
        probe2 = MockProbe(src_ip="10.0.0.2", features={"tool_class": "xss"})
        
        wrapper(probe1)
        wrapper(probe2)
        
        wrapper.reset(src_ip="10.0.0.1")
        
        assert "10.0.0.1" not in wrapper._windows
        assert "10.0.0.2" in wrapper._windows
    
    def test_wrapper_consistent_output(self):
        """Wrapper should produce consistent output for same probe sequence."""
        wrapper = WindowedLearnedProbeEncoder(output_dim=256, window_size=3)
        
        probes = [
            MockProbe(src_ip="10.0.0.1", features={"tool_class": "sqli_exploit"}),
            MockProbe(src_ip="10.0.0.1", features={"tool_class": "xss"}),
            MockProbe(src_ip="10.0.0.1", features={"tool_class": "cmd_inject"}),
        ]
        
        # Encode probes
        outputs = [wrapper(p) for p in probes]
        
        # Reset and encode again
        wrapper.reset()
        outputs2 = [wrapper(p) for p in probes]
        
        # Outputs should be identical
        for o1, o2 in zip(outputs, outputs2):
            assert np.allclose(o1, o2)


class TestIntegration:
    """Integration tests for the encoder with DANGBridge."""
    
    def test_dangbridge_with_learned_encoder(self):
        """DANGBridge should work with use_learned_encoder=True."""
        import asyncio
        from dangbridge import DANGBridge
        from src.brain_interface import MockMesh
        from src.parser import AttackerProbe
        
        mesh = MockMesh()
        bridge = DANGBridge(
            mesh=mesh,
            use_learned_encoder=True,
            probe_encoder_dim=256,
        )
        
        # Verify the encoder is the wrapper
        assert isinstance(bridge._encoder, WindowedLearnedProbeEncoder)
        
        # Create a probe
        probe = AttackerProbe(
            probe_id="test_probe",
            timestamp=1000.0,
            src_ip="10.0.0.1",
            target_asset="/login",
            features={
                "tool_class": "sqli_exploit",
                "is_attacker_suspected": True,
                "inter_probe_delay_ms": 1000,
                "concurrency_level": 1,
                "session_duration_sec": 10,
            },
            synapse_keys=[("10.0.0.1", "/login")],
        )
        
        # Run ingest_probe
        result = asyncio.run(bridge.ingest_probe(probe))
        
        # Should succeed
        assert result.probe_id == "test_probe"
    
    def test_dangbridge_fallback_to_default(self):
        """DANGBridge should fall back to DefaultProbeEncoder if learned encoder fails."""
        from dangbridge import DANGBridge, DefaultProbeEncoder
        from src.brain_interface import MockMesh
        
        mesh = MockMesh()
        
        # Simulate learned encoder not available
        import dangbridge
        original_available = dangbridge.LEARNED_ENCODER_AVAILABLE
        dangbridge.LEARNED_ENCODER_AVAILABLE = False
        
        try:
            bridge = DANGBridge(
                mesh=mesh,
                use_learned_encoder=True,
                probe_encoder_dim=256,
            )
            
            # Should fall back to DefaultProbeEncoder
            assert isinstance(bridge._encoder, DefaultProbeEncoder)
        finally:
            dangbridge.LEARNED_ENCODER_AVAILABLE = original_available


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
