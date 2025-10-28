"""
Specialized Visual Agents inspired by different photoreceptor cells
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_agent import BaseVisualAgent


class EdgeMotionAgent(BaseVisualAgent):
    """
    Rod-like agent: Specialized in edge detection and motion patterns.
    High sensitivity to changes and boundaries, like rod cells in low light.
    """
    
    def __init__(self, agent_id: str = "edge_motion_agent", input_channels: int = 3):
        super(EdgeMotionAgent, self).__init__(agent_id, "edge_motion", input_channels)
        
        # Edge detection convolutions (Sobel-like filters)
        self.edge_conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        # Attention mechanism
        self.attention_net = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract edge and gradient features"""
        return self.edge_conv(x)
    
    def compute_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Focus on regions with high gradients (edges)"""
        # Compute gradient magnitude
        grad_x = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        grad_y = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        
        # Pad to original size
        grad_x = F.pad(grad_x, (0, 1, 0, 0))
        grad_y = F.pad(grad_y, (0, 0, 0, 1))
        
        gradient_input = torch.cat([grad_x, grad_y], dim=1)
        gradient_input = gradient_input[:, :3, :, :]  # Take first 3 channels
        
        attention = self.attention_net(gradient_input)
        return attention


class ColorSpecificAgent(BaseVisualAgent):
    """
    Cone-like agent: Specialized in specific color/frequency ranges.
    Similar to S, M, L cones that respond to different wavelengths.
    """
    
    def __init__(self, agent_id: str, color_channel: str, input_channels: int = 3):
        """
        Args:
            agent_id: Unique identifier
            color_channel: 'red', 'green', 'blue', or 'all'
        """
        super(ColorSpecificAgent, self).__init__(agent_id, f"color_{color_channel}", input_channels)
        self.color_channel = color_channel
        
        # Channel mapping
        self.channel_map = {'red': 0, 'green': 1, 'blue': 2}
        
        # Color-specific feature extraction
        self.color_conv = nn.Sequential(
            nn.Conv2d(1 if color_channel != 'all' else 3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        # Attention for color-specific regions
        self.attention_net = nn.Sequential(
            nn.Conv2d(1 if color_channel != 'all' else 3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract color-specific features"""
        if self.color_channel != 'all':
            channel_idx = self.channel_map[self.color_channel]
            x_channel = x[:, channel_idx:channel_idx+1, :, :]
        else:
            x_channel = x
            
        return self.color_conv(x_channel)
    
    def compute_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Focus on regions with high intensity in this color channel"""
        if self.color_channel != 'all':
            channel_idx = self.channel_map[self.color_channel]
            x_channel = x[:, channel_idx:channel_idx+1, :, :]
        else:
            x_channel = x
            
        attention = self.attention_net(x_channel)
        return attention


class DetailAgent(BaseVisualAgent):
    """
    Fovea-like agent: High-resolution detail extraction.
    Focuses on central regions with high information density.
    """
    
    def __init__(self, agent_id: str = "detail_agent", input_channels: int = 3):
        super(DetailAgent, self).__init__(agent_id, "detail", input_channels)
        
        # Deep network for fine details
        self.detail_conv = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        
        # Attention focuses on high-frequency regions
        self.attention_net = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract fine-grained details"""
        return self.detail_conv(x)
    
    def compute_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Focus on regions with high detail/texture"""
        attention = self.attention_net(x)
        return attention


class ContextAgent(BaseVisualAgent):
    """
    Peripheral-like agent: Broad receptive field for global context.
    Uses larger kernels and pooling for wide-area understanding.
    """
    
    def __init__(self, agent_id: str = "context_agent", input_channels: int = 3):
        super(ContextAgent, self).__init__(agent_id, "context", input_channels)
        
        # Large receptive field for context
        self.context_conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        )
        
        # Global attention
        self.attention_net = nn.Sequential(
            nn.AdaptiveAvgPool2d((16, 16)),
            nn.Conv2d(input_channels, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1),
            nn.Sigmoid(),
            nn.Upsample(scale_factor=16, mode='bilinear', align_corners=False)
        )
        
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract global context features"""
        return self.context_conv(x)
    
    def compute_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Provide broad, global attention"""
        B, C, H, W = x.shape
        attention = self.attention_net(x)
        # Resize to match input
        attention = F.interpolate(attention, size=(H, W), mode='bilinear', align_corners=False)
        return attention
