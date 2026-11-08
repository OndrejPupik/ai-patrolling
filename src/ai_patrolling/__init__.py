from gymnasium.envs.registration import register

from ai_patrolling import graphs
from ai_patrolling.baselines import CyclicPolicy
from ai_patrolling.env import PatrolEnv

register(id="Patrolling-v0", entry_point="ai_patrolling.env:PatrolEnv")

__all__ = ["PatrolEnv", "graphs", "CyclicPolicy"]
