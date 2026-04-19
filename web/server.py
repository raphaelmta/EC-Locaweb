"""
FastAPI server para a Web UI custom do AIOps Agent.

Serve o frontend estático e expõe API REST para o agente conversacional
e endpoints de dados/charts.
"""

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Setup ───────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AIOps Locaweb Dashboard",
    description="Agente conversacional com modelos preditivos para AIOps",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve arquivos estáticos (HTML, CSS, JS)
WEB_DIR = Path(__file__).parent
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# ── Models ──────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    response: str
    charts: list[dict] = []


# ── Agent Session ───────────────────────────────────────────────────────
_agent_runner = None
_sessions: dict = {}


def _get_agent():
    """Inicializa o agente ADK sob demanda."""
    global _agent_runner
    if _agent_runner is None:
        try:
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService

            from aiops_agent.agent import root_agent

            session_service = InMemorySessionService()
            _agent_runner = {
                "runner": Runner(
                    agent=root_agent,
                    app_name="aiops_locaweb",
                    session_service=session_service,
                ),
                "session_service": session_service,
            }
        except Exception as e:
            logger.error("Erro ao inicializar agente: %s", e)
            raise HTTPException(500, f"Erro ao inicializar agente: {e}")
    return _agent_runner


# ── Endpoints ───────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve a página principal do dashboard."""
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(404, "index.html não encontrado")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Processa uma mensagem do chat e retorna a resposta do agente."""
    try:
        agent = _get_agent()
        runner = agent["runner"]
        session_service = agent["session_service"]

        # Cria ou reutiliza sessão
        session_id = request.session_id
        if session_id not in _sessions:
            session = await session_service.create_session(
                app_name="aiops_locaweb",
                user_id="web_user",
            )
            _sessions[session_id] = session.id
        else:
            session = await session_service.get_session(
                app_name="aiops_locaweb",
                user_id="web_user",
                session_id=_sessions[session_id],
            )

        # Envia mensagem
        from google.genai.types import Content, Part

        user_content = Content(
            role="user",
            parts=[Part(text=request.message)],
        )

        response_text = ""
        async for event in runner.run_async(
            user_id="web_user",
            session_id=session.id if session else _sessions[session_id],
            new_message=user_content,
        ):
            if hasattr(event, "content") and event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        response_text += part.text

        return ChatResponse(response=response_text or "Desculpe, não consegui processar sua mensagem.")

    except Exception as e:
        logger.error("Erro no chat: %s", e, exc_info=True)
        return ChatResponse(
            response=f"⚠️ Erro ao processar: {str(e)}\n\nVerifique se as credenciais GCP estão configuradas."
        )


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "version": "1.0.0"}


@app.get("/api/data/summary")
async def data_summary():
    """Retorna resumo dos dados carregados."""
    try:
        from aiops_agent.tools.data_tools import get_data_summary
        result = get_data_summary()
        return JSONResponse(content=json.loads(result.replace("'", '"')))
    except Exception as e:
        return JSONResponse(content={"error": str(e)})


@app.get("/api/data/load")
async def load_data():
    """Carrega o dataset e treina os modelos."""
    try:
        from aiops_agent.tools.data_tools import load_dataset
        result = load_dataset()
        return JSONResponse(content={"result": result})
    except Exception as e:
        return JSONResponse(content={"error": str(e)})


@app.get("/api/kpi")
async def kpi():
    """Retorna KPIs calculados."""
    try:
        from aiops_agent.tools.kpi_tools import calculate_kpi
        result = calculate_kpi()
        return JSONResponse(content={"result": result})
    except Exception as e:
        return JSONResponse(content={"error": str(e)})


@app.get("/api/forecast/{horizon}")
async def forecast(horizon: int = 7):
    """Retorna previsão de volume."""
    try:
        from aiops_agent.tools.forecast_tools import predict_volume
        result = predict_volume(horizon=horizon)
        return JSONResponse(content={"result": result})
    except Exception as e:
        return JSONResponse(content={"error": str(e)})


@app.get("/api/anomalies/{period}")
async def anomalies(period: str = "30d"):
    """Retorna anomalias detectadas."""
    try:
        from aiops_agent.tools.anomaly_tools import detect_anomalies
        result = detect_anomalies(period=period)
        return JSONResponse(content={"result": result})
    except Exception as e:
        return JSONResponse(content={"error": str(e)})
