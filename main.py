#!/usr/bin/env python3
"""
AIOps Locaweb — Entrypoint principal.

Modos de execução:
  1. Web UI:  python main.py web        → Dashboard interativo (FastAPI)
  2. ADK Web: python main.py adk        → ADK Web UI padrão
  3. CLI:     python main.py chat       → Chat no terminal
"""

import argparse
import os
import sys
from pathlib import Path

# Se for executado fora do .venv do projeto, re-executa automaticamente com o Python do .venv
_VENV_PYTHON = Path(__file__).resolve().parent / ".venv" / "bin" / "python"
if _VENV_PYTHON.exists() and Path(sys.executable).resolve() != _VENV_PYTHON.resolve():
    os.execv(str(_VENV_PYTHON), [str(_VENV_PYTHON)] + sys.argv)



def run_web(args):
    """Inicia a Web UI custom com FastAPI + Uvicorn."""
    import uvicorn
    from aiops_agent.config import MODEL_LLM, WEB_HOST, WEB_PORT

    host = args.host or WEB_HOST
    port = args.port or WEB_PORT

    print(f"\n🧠 AIOps Locaweb Dashboard")
    print(f"   ↳ http://{host}:{port}")
    print(f"   ↳ Modelo: {MODEL_LLM}")
    print(f"   ↳ Ctrl+C para parar\n")

    uvicorn.run(
        "web.server:app",
        host=host,
        port=port,
        reload=args.reload,
        log_level="info",
    )


def run_adk(args):
    """Inicia a ADK Web UI padrão."""
    import subprocess

    print("\n🧠 Iniciando ADK Web UI...")
    print("   ↳ adk web aiops_agent\n")

    subprocess.run(
        [sys.executable, "-m", "google.adk", "web", "aiops_agent"],
        cwd=".",
    )


def run_chat(args):
    """Chat interativo no terminal."""
    import asyncio

    async def _chat_loop():
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai.types import Content, Part

        from aiops_agent.agent import root_agent
        from aiops_agent.config import MODEL_LLM
        from aiops_agent.utils.logger import setup_logging

        setup_logging("INFO")

        session_service = InMemorySessionService()
        runner = Runner(
            agent=root_agent,
            app_name="aiops_locaweb",
            session_service=session_service,
        )

        session = await session_service.create_session(
            app_name="aiops_locaweb",
            user_id="cli_user",
        )

        print("\n🧠 AIOps Locaweb — Chat Terminal")
        print(f"   ↳ Modelo: {MODEL_LLM}")
        print("   ↳ Digite 'sair' para encerrar\n")

        while True:
            try:
                user_input = input("👤 Você: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ("sair", "exit", "quit"):
                    print("\n👋 Até logo!")
                    break

                message = Content(
                    role="user",
                    parts=[Part(text=user_input)],
                )

                print("\n🤖 AIOps: ", end="", flush=True)

                async for event in runner.run_async(
                    user_id="cli_user",
                    session_id=session.id,
                    new_message=message,
                ):
                    if (
                        hasattr(event, "content")
                        and event.content
                        and event.content.parts
                    ):
                        for part in event.content.parts:
                            if hasattr(part, "text") and part.text:
                                print(part.text, end="", flush=True)

                print("\n")

            except KeyboardInterrupt:
                print("\n\n👋 Até logo!")
                break
            except Exception as e:
                print(f"\n⚠️ Erro: {e}\n")

    asyncio.run(_chat_loop())


def main():
    parser = argparse.ArgumentParser(
        description="🧠 AIOps Locaweb — Agente conversacional com modelos preditivos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python main.py web              # Dashboard interativo
  python main.py web --port 3000  # Dashboard na porta 3000
  python main.py adk              # ADK Web UI padrão
  python main.py chat             # Chat no terminal
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Modo de execução")

    # Web UI
    web_parser = subparsers.add_parser("web", help="Dashboard interativo (FastAPI)")
    web_parser.add_argument("--host", default=None, help="Host (default: 0.0.0.0)")
    web_parser.add_argument("--port", type=int, default=None, help="Porta (default: 8080)")
    web_parser.add_argument("--reload", action="store_true", help="Auto-reload em dev")

    # ADK Web
    subparsers.add_parser("adk", help="ADK Web UI padrão")

    # Chat CLI
    subparsers.add_parser("chat", help="Chat no terminal")

    args = parser.parse_args()

    if args.command == "web":
        run_web(args)
    elif args.command == "adk":
        run_adk(args)
    elif args.command == "chat":
        run_chat(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
