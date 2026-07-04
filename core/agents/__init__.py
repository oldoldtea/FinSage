"""Agent 模块。

包含多空辩论Agent、投资人角色Agent、信号标准化等。
"""

from core.agents.schemas import SignalOutput, SignalLevel, TimeHorizon
from core.agents.bull_analyst import BullAnalyst
from core.agents.bear_analyst import BearAnalyst
from core.agents.debate_manager import DebateManager, DebateResult

__all__ = [
    "SignalOutput",
    "SignalLevel",
    "TimeHorizon",
    "BullAnalyst",
    "BearAnalyst",
    "DebateManager",
    "DebateResult",
]
