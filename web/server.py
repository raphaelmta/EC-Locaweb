"""
FastAPI server para a Web UI custom do AIOps Agent.

Serve o frontend estático e expõe API REST para o agente conversacional
e endpoints de dados/charts.

As tools do agente devolvem JSON (ver ``aiops_agent.utils.serialization``),
então os endpoints apenas repassam o payload já desserializado.
"""

import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Setup ───────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent


# ── Estado do treino ────────────────────────────────────────────────────
class TrainingState:
    """Estado compartilhado do carregamento/treino dos modelos.

    O treino leva ~15s sobre 122k registros — tempo demais para segurar
    uma requisição HTTP. Roda em background e o frontend acompanha via
    ``GET /api/status``.
    """

    def __init__(self) -> None:
        self.status: str = "idle"  # idle | loading | training | ready | error
        self.mensagem: str = "Aguardando carregamento dos dados"
        self.metricas: dict = {}
        self.erro: Optional[str] = None
        self.dados_carregados: bool = False
        self.modelos_treinados: bool = False
        self.iniciado_em: Optional[float] = None
        self.duracao_s: Optional[float] = None
        self._lock = asyncio.Lock()

    def to_dict(self) -> dict:
        from aiops_agent.config import MODEL_LLM

        return {
            "status": self.status,
            "mensagem": self.mensagem,
            "modelo_llm": MODEL_LLM,
            "dados_carregados": self.dados_carregados,
            "modelos_treinados": self.modelos_treinados,
            "metricas": self.metricas,
            "erro": self.erro,
            "duracao_s": self.duracao_s,
        }


_state = TrainingState()


def _modelos_em_disco() -> bool:
    """Indica se há modelos já persistidos de uma execução anterior."""
    from aiops_agent.config import MODEL_DATA_DIR

    return any(Path(MODEL_DATA_DIR).glob("*.joblib"))


def _treinar_sync() -> dict:
    """Executa o pipeline completo de carga + treino (bloqueante)."""
    from aiops_agent.tools.data_tools import load_dataset

    return json.loads(load_dataset())


async def _treinar_background() -> None:
    """Dispara o treino em thread separada, atualizando o estado global."""
    async with _state._lock:
        if _state.status in ("loading", "training"):
            return
        _state.status = "training"
        _state.mensagem = "Treinando os 4 modelos preditivos..."
        _state.erro = None
        _state.iniciado_em = time.perf_counter()

    try:
        resultado = await asyncio.to_thread(_treinar_sync)
        _state.metricas = resultado.get("modelos", {})
        _state.dados_carregados = True
        _state.modelos_treinados = True
        _state.status = "ready"
        total = resultado.get("dados", {}).get("total_registros", 0)
        _state.mensagem = f"{total:,} incidentes carregados — modelos treinados".replace(",", ".")
    except Exception as e:  # noqa: BLE001 — precisa reportar qualquer falha à UI
        logger.error("Falha no treino: %s", e, exc_info=True)
        _state.status = "error"
        _state.erro = str(e)
        _state.mensagem = "Falha ao treinar os modelos"
    finally:
        if _state.iniciado_em is not None:
            _state.duracao_s = round(time.perf_counter() - _state.iniciado_em, 1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pré-carrega os dados no startup para o primeiro request não pagar o custo."""
    try:
        from aiops_agent.data.pipeline import load_data

        _state.status = "loading"
        _state.mensagem = "Carregando dataset..."
        df = await asyncio.to_thread(load_data)
        _state.dados_carregados = True

        if _modelos_em_disco():
            _state.modelos_treinados = True
            _state.status = "ready"
            _state.mensagem = (
                f"{len(df):,} incidentes carregados — modelos restaurados do disco"
            ).replace(",", ".")
        else:
            _state.status = "idle"
            _state.mensagem = (
                f"{len(df):,} incidentes carregados — modelos ainda não treinados"
            ).replace(",", ".")
        logger.info("Startup: %s", _state.mensagem)
    except Exception as e:  # noqa: BLE001
        logger.warning("Não foi possível pré-carregar os dados: %s", e)
        _state.status = "idle"
        _state.mensagem = "Dados não carregados"

    yield


app = FastAPI(
    title="AIOps Locaweb Dashboard",
    description="Agente conversacional com modelos preditivos para AIOps",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
    return _agent_runner


# ── Helper ──────────────────────────────────────────────────────────────
def _tool_json(fn, *args, **kwargs) -> Any:
    """Chama uma tool e desserializa o JSON de retorno.

    Args:
        fn: Tool do agente (retorna string JSON).

    Returns:
        Payload desserializado, ou dict de erro se a tool falhar.
    """
    try:
        return json.loads(fn(*args, **kwargs))
    except json.JSONDecodeError as e:
        logger.error("Tool %s devolveu JSON inválido: %s", getattr(fn, "__name__", fn), e)
        return {"status": "erro", "mensagem": f"Resposta inválida da tool: {e}"}
    except Exception as e:  # noqa: BLE001
        logger.error("Tool %s falhou: %s", getattr(fn, "__name__", fn), e, exc_info=True)
        return {"status": "erro", "mensagem": str(e)}


# ── Endpoints — básicos ─────────────────────────────────────────────────

def _versionar_assets(html: str) -> str:
    """Anexa a mtime de cada asset estático à sua URL.

    Sem isso o navegador serve app.js/styles.css do cache sem revalidar (o
    StaticFiles só manda ETag e Last-Modified), e uma alteração no frontend
    parece não ter efeito nenhum.

    Args:
        html: Conteúdo do index.html.

    Returns:
        HTML com ``/static/<arquivo>?v=<mtime>`` nas referências.
    """
    def _sub(m: re.Match) -> str:
        arquivo = m.group(1)
        caminho = WEB_DIR / arquivo
        if not caminho.exists():
            return m.group(0)
        return f"/static/{arquivo}?v={int(caminho.stat().st_mtime)}"

    return re.sub(r"/static/([\w.\-]+)", _sub, html)


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve a página principal do dashboard."""
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(404, "index.html não encontrado")

    html = _versionar_assets(html_path.read_text(encoding="utf-8"))
    # A própria página nunca pode ser cacheada: é ela que carrega as URLs
    # versionadas dos assets.
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "version": "1.1.0"}


@app.get("/api/status")
async def status():
    """Estado atual da carga de dados e do treino dos modelos."""
    return _state.to_dict()


@app.post("/api/train")
async def train():
    """Dispara o carregamento dos dados e o treino dos 4 modelos em background."""
    if _state.status == "training":
        return {"status": "training", "mensagem": "Treino já em andamento"}
    asyncio.create_task(_treinar_background())
    return {"status": "training", "mensagem": "Treino iniciado"}


# ── Endpoints — chat ────────────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Processa uma mensagem do chat e retorna a resposta do agente."""
    try:
        agent = _get_agent()
        runner = agent["runner"]
        session_service = agent["session_service"]

        session_id = request.session_id
        if session_id not in _sessions:
            session = await session_service.create_session(
                app_name="aiops_locaweb",
                user_id="web_user",
            )
            _sessions[session_id] = session.id

        from google.genai.types import Content, Part

        user_content = Content(role="user", parts=[Part(text=request.message)])

        response_text = ""
        async for event in runner.run_async(
            user_id="web_user",
            session_id=_sessions[session_id],
            new_message=user_content,
        ):
            if getattr(event, "content", None) and event.content.parts:
                for part in event.content.parts:
                    if getattr(part, "text", None):
                        response_text += part.text

        return ChatResponse(
            response=response_text or "Desculpe, não consegui processar sua mensagem."
        )

    except Exception as e:  # noqa: BLE001
        logger.error("Erro no chat: %s", e, exc_info=True)
        return ChatResponse(
            response=f"⚠️ Erro ao processar: {e}\n\n"
            "Verifique se as credenciais GCP estão configuradas."
        )


# ── Endpoints — dados e modelos ─────────────────────────────────────────

@app.get("/api/data/summary")
async def data_summary():
    """Resumo estatístico do dataset carregado."""
    from aiops_agent.tools.data_tools import get_data_summary

    return JSONResponse(content=_tool_json(get_data_summary))


@app.get("/api/kpi")
async def kpi():
    """KPIs operacionais calculados (OLA violado e volume, P2 e P3)."""
    from aiops_agent.tools.kpi_tools import calculate_kpi

    return JSONResponse(content=_tool_json(calculate_kpi))


@app.get("/api/forecast/{horizon}")
async def forecast(horizon: int = 7):
    """Previsão de volume de incidentes para os próximos ``horizon`` dias."""
    from aiops_agent.tools.forecast_tools import predict_volume

    return JSONResponse(content=_tool_json(predict_volume, horizon=horizon))


@app.get("/api/anomalies/{period}")
async def anomalies(period: str = "30d"):
    """Anomalias operacionais detectadas no período."""
    from aiops_agent.tools.anomaly_tools import detect_anomalies

    return JSONResponse(content=_tool_json(detect_anomalies, period=period))


@app.get("/api/cluster")
async def cluster():
    """Perfis dos clusters de incidentes (K-Means + PCA)."""
    from aiops_agent.tools.cluster_tools import segment_incidents

    return JSONResponse(content=_tool_json(segment_incidents))


@app.get("/api/cluster/{cluster_id}")
async def cluster_detail(cluster_id: int):
    """Perfil detalhado de um cluster específico."""
    from aiops_agent.tools.cluster_tools import cluster_profile

    return JSONResponse(content=_tool_json(cluster_profile, cluster_id=cluster_id))


@app.get("/api/ola")
async def ola():
    """Dashboard consolidado de risco de OLA/SLA."""
    from aiops_agent.tools.ola_tools import ola_dashboard

    return JSONResponse(content=_tool_json(ola_dashboard))


@app.get("/api/ola/risk")
async def ola_risk(priority: str = "2 - Alta", category: str = "", group: str = "", hour: int = -1):
    """Risco de violação de OLA para um cenário específico."""
    from aiops_agent.tools.ola_tools import predict_ola_risk

    return JSONResponse(
        content=_tool_json(
            predict_ola_risk, priority=priority, category=category, group=group, hour=hour
        )
    )


# ── Endpoints — gráficos ────────────────────────────────────────────────

@app.get("/api/charts/{nome}")
async def chart(nome: str, horizon: int = 7, period: str = "90d"):
    """Renderiza um gráfico como PNG base64.

    Args:
        nome: 'forecast', 'kpi', 'anomalies' ou 'clusters'.
        horizon: Horizonte de previsão (só para 'forecast').
        period: Janela de análise (só para 'anomalies').

    Returns:
        ``{"imagem": "data:image/png;base64,..."}`` ou erro.
    """
    from web.charts_service import gerar_grafico

    try:
        b64 = await asyncio.to_thread(gerar_grafico, nome, horizon=horizon, period=period)
        if b64 is None:
            raise HTTPException(404, f"Gráfico '{nome}' não reconhecido")
        return {"imagem": f"data:image/png;base64,{b64}"}
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        logger.error("Erro ao gerar gráfico '%s': %s", nome, e, exc_info=True)
        return JSONResponse(status_code=500, content={"status": "erro", "mensagem": str(e)})
