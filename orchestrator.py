"""
Visual Cortex Orchestrator - Manages and coordinates multiple visual agents
Inspired by the visual cortex's integration of signals from different photoreceptors
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from agents import BaseVisualAgent


class VisualCortexOrchestrator(nn.Module):
    """
    Central orchestrator that manages multiple specialized visual agents.
    Acts like the visual cortex, integrating information from different
    "photoreceptor" agents to form a complete understanding.
    """
    
    def __init__(self, agents: List[BaseVisualAgent], num_classes: int = 10):
        super(VisualCortexOrchestrator, self).__init__()
        self.agents = nn.ModuleList(agents)
        self.num_agents = len(agents)
        self.num_classes = num_classes
        
        # Calculate total feature dimensions from all agents
        self.total_feature_dim = self._calculate_feature_dim()
        
        # Cross-agent communication module
        self.communication_net = CrossAgentCommunication(self.num_agents)
        
        # Feature fusion network
        self.fusion_net = FeatureFusion(self.total_feature_dim, num_classes)
        
        # Adaptive weighting for agent contributions
        self.agent_weights = nn.Parameter(torch.ones(self.num_agents) / self.num_agents)
        
    def _calculate_feature_dim(self) -> int:
        """Calculate total feature dimensions from a dummy forward pass"""
        dummy_input = torch.randn(1, 3, 224, 224)
        total_dim = 0
        
        with torch.no_grad():
            for agent in self.agents:
                output = agent(dummy_input)
                features = output['features']
                # Global average pooling to get feature vector
                pooled = F.adaptive_avg_pool2d(features, (1, 1))
                total_dim += pooled.shape[1]
        
        return total_dim
    
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> Dict:
        """
        Forward pass through the agentic visual system.
        
        Args:
            x: Input tensor (B, C, H, W)
            return_attention: Whether to return attention maps
            
        Returns:
            Dictionary containing predictions and optional attention maps
        """
        batch_size = x.shape[0]
        agent_outputs = []
        
        # Step 1: Each agent processes the input independently
        for agent in self.agents:
            output = agent(x)
            agent_outputs.append(output)
        
        # Step 2: Inter-agent communication
        # Agents share information and adjust their understanding
        communicated_outputs = self.communication_net(agent_outputs)
        
        # Step 3: Feature extraction and pooling
        feature_vectors = []
        confidences = []
        attention_maps = {}
        
        for i, output in enumerate(communicated_outputs):
            features = output['features']
            # Global average pooling
            pooled_features = F.adaptive_avg_pool2d(features, (1, 1))
            pooled_features = pooled_features.view(batch_size, -1)
            feature_vectors.append(pooled_features)
            
            confidences.append(output['confidence'])
            
            if return_attention:
                attention_maps[output['agent_id']] = output['attention']
        
        # Step 4: Adaptive weighting based on confidence
        confidences_tensor = torch.stack(confidences, dim=1)  # (B, num_agents)
        normalized_confidences = F.softmax(confidences_tensor, dim=1)
        
        # Combine with learned weights
        agent_weights_normalized = F.softmax(self.agent_weights, dim=0)
        final_weights = normalized_confidences * agent_weights_normalized.unsqueeze(0)
        final_weights = final_weights / final_weights.sum(dim=1, keepdim=True)
        
        # Step 5: Fuse features from all agents
        concatenated_features = torch.cat(feature_vectors, dim=1)
        
        # Step 6: Final classification
        output = self.fusion_net(concatenated_features, final_weights)
        
        result = {
            'logits': output,
            'predictions': torch.argmax(output, dim=1),
            'agent_weights': final_weights,
            'confidences': confidences_tensor
        }
        
        if return_attention:
            result['attention_maps'] = attention_maps
        
        return result
    
    def get_agent_contributions(self, x: torch.Tensor) -> Dict[str, float]:
        """
        Analyze which agents contribute most to the decision.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Dictionary mapping agent IDs to contribution scores
        """
        with torch.no_grad():
            output = self.forward(x)
            weights = output['agent_weights'].mean(dim=0)  # Average across batch
            
            contributions = {}
            for i, agent in enumerate(self.agents):
                contributions[agent.agent_id] = weights[i].item()
            
            return contributions


class CrossAgentCommunication(nn.Module):
    """
    Enables communication between agents, allowing them to share
    information and refine their understanding.
    """
    
    def __init__(self, num_agents: int, communication_dim: int = 128):
        super(CrossAgentCommunication, self).__init__()
        self.num_agents = num_agents
        self.communication_dim = communication_dim
        
        # Message passing network
        self.message_encoder = nn.Sequential(
            nn.Linear(communication_dim, communication_dim),
            nn.ReLU(),
            nn.Linear(communication_dim, communication_dim)
        )
        
        # Attention for message aggregation
        self.message_attention = nn.MultiheadAttention(
            embed_dim=communication_dim,
            num_heads=4,
            batch_first=True
        )
        
    def forward(self, agent_outputs: List[Dict]) -> List[Dict]:
        """
        Enable agents to communicate and refine their outputs.
        
        Args:
            agent_outputs: List of output dictionaries from each agent
            
        Returns:
            Updated agent outputs after communication
        """
        # For now, return outputs as-is (communication can be enhanced)
        # In a more advanced version, agents would exchange messages
        # and update their feature representations
        
        # Extract confidence scores for cross-agent awareness
        confidences = torch.stack([out['confidence'] for out in agent_outputs], dim=1)
        
        # Each agent can see others' confidence (simple communication)
        for i, output in enumerate(agent_outputs):
            output['peer_confidences'] = confidences
        
        return agent_outputs


class FeatureFusion(nn.Module):
    """
    Fuses features from multiple agents into final predictions.
    """
    
    def __init__(self, input_dim: int, num_classes: int):
        super(FeatureFusion, self).__init__()
        
        self.fusion_layers = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, features: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Fuse features and produce final predictions.
        
        Args:
            features: Concatenated features from all agents
            weights: Optional per-agent weights (B, num_agents)
            
        Returns:
            Class logits (B, num_classes)
        """
        # If weights provided, could apply weighted fusion here
        # For now, use concatenated features directly
        return self.fusion_layers(features)


class AgenticCNN(nn.Module):
    """
    Complete Bio-Inspired Agentic CNN Architecture.
    Easy-to-use wrapper for the entire system.
    """
    
    def __init__(self, num_classes: int = 10, input_channels: int = 3):
        super(AgenticCNN, self).__init__()
        
        # Create specialized agents (like different photoreceptor types)
        from agents import EdgeMotionAgent, ColorSpecificAgent, DetailAgent, ContextAgent
        
        agents = [
            EdgeMotionAgent(input_channels=input_channels),
            ColorSpecificAgent("red_cone_agent", "red", input_channels=input_channels),
            ColorSpecificAgent("green_cone_agent", "green", input_channels=input_channels),
            ColorSpecificAgent("blue_cone_agent", "blue", input_channels=input_channels),
            DetailAgent(input_channels=input_channels),
            ContextAgent(input_channels=input_channels)
        ]
        
        self.orchestrator = VisualCortexOrchestrator(agents, num_classes)
        
    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """Forward pass through the agentic system"""
        return self.orchestrator(x, return_attention)
    
    def get_agent_contributions(self, x: torch.Tensor):
        """Get contribution scores for each agent"""
        return self.orchestrator.get_agent_contributions(x)
