"""
Agentic CNN Agents Module
Bio-inspired visual processing agents
"""

from .base_agent import BaseVisualAgent
from .specialized_agents import (
    EdgeMotionAgent,
    ColorSpecificAgent,
    DetailAgent,
    ContextAgent
)

__all__ = [
    'BaseVisualAgent',
    'EdgeMotionAgent',
    'ColorSpecificAgent',
    'DetailAgent',
    'ContextAgent'
]
