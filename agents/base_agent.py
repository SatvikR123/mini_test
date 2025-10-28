"""
Base Agent class for the Bio-Inspired Agentic CNN Architecture
Inspired by photoreceptor cells in the human eye
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional


class BaseVisualAgent(ABC, nn.Module):
    """
    Abstract base class for visual processing agents.
    Each agent represents a specialized visual processing unit,
    analogous to different types of photoreceptor cells.
    """
    
    def __init__(self, agent_id: str, agent_type: str, input_channels: int = 3):
        super(BaseVisualAgent, self).__init__()
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.input_channels = input_channels
        self.confidence_threshold = 0.5
        self.attention_map = None
        
    @abstractmethod
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input based on agent's specialization.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Feature tensor
        """
        pass
    
    @abstractmethod
    def compute_attention(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute attention map indicating regions of interest for this agent.
        This is the "agentic" decision-making component.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Attention map (B, 1, H, W)
        """
        pass
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass with agentic behavior.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Dictionary containing:
                - features: Extracted features
                - attention: Attention map
                - confidence: Agent's confidence in its analysis
        """
        # Compute where this agent should focus (agentic decision)
        attention = self.compute_attention(x)
        self.attention_map = attention
        
        # Apply attention to input
        attended_input = x * attention
        
        # Extract specialized features
        features = self.extract_features(attended_input)
        
        # Compute confidence score
        confidence = self.compute_confidence(attention, features)
        
        return {
            'features': features,
            'attention': attention,
            'confidence': confidence,
            'agent_id': self.agent_id,
            'agent_type': self.agent_type
        }
    
    def compute_confidence(self, attention: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Compute agent's confidence in its analysis.
        
        Args:
            attention: Attention map
            features: Extracted features
            
        Returns:
            Confidence score (B,)
        """
        # Confidence based on attention strength and feature magnitude
        attention_strength = attention.mean(dim=[1, 2, 3])
        feature_magnitude = features.abs().mean(dim=[1, 2, 3])
        confidence = (attention_strength + feature_magnitude) / 2
        return confidence
    
    def communicate(self, message: Dict) -> Dict:
        """
        Process messages from other agents (inter-agent communication).
        
        Args:
            message: Message dictionary from another agent
            
        Returns:
            Response dictionary
        """
        return {
            'agent_id': self.agent_id,
            'received': True,
            'response': None
        }
