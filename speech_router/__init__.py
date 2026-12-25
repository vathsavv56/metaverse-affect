"""Affectar speech router: a small FastAPI service in front of the local Hex app.

Indic-language audio is routed to the imported SraVaani GGUF model and other
languages to Cohere Transcribe, both served by Hex's localhost HTTP API.
"""

__version__ = "1.0.0"
