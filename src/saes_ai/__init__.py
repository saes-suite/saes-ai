"""SAES-AI: Conversational Statistical AI Assistant backend for SAES Studio."""

from saes_ai._version import __version__ as __version__
from saes_ai.chat.agent import StatisticalChatAgent
from saes_ai.chat.context import build_analysis_context
from saes_ai.chat.prompts import STATISTICAL_SYSTEM_PROMPT
from saes_ai.server.routes import router as chat_router

__all__ = [
    "StatisticalChatAgent",
    "build_analysis_context",
    "STATISTICAL_SYSTEM_PROMPT",
    "chat_router",
]
