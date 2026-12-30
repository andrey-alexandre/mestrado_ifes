"""Diagnóstico ISOLADO (não faz parte do pipeline, não grava log oficial)
do timeout persistente na execução C25. Faz UMA chamada de texto simples
(sem imagem) ao Gemini com `max_retries=0` e `timeout` curto, para que o
LangChain NUNCA absorva um 429/503 em retry silencioso -- qualquer erro
real do provedor aparece imediatamente no terminal, em vez de um timeout
mudo.

Uso:
    export GOOGLE_API_KEY=...
    python scripts/diagnose_gemini_timeout.py
"""
from __future__ import annotations

import os
import sys
import time

from langchain_google_genai import ChatGoogleGenerativeAI

MODEL = "gemini-3.1-flash-lite"


def main() -> None:
    if not os.environ.get("GOOGLE_API_KEY"):
        print("ERRO: GOOGLE_API_KEY não definido neste shell.")
        sys.exit(1)

    llm = ChatGoogleGenerativeAI(
        model=MODEL,
        temperature=0,
        google_api_key=os.environ["GOOGLE_API_KEY"],
        max_retries=0,   # nunca retry silencioso -- qualquer erro aparece na hora
        timeout=30,      # se nem isso responder em 30s, o problema é de conexão, não de cota
    )

    print(f"Chamando {MODEL} (texto simples, sem imagem, max_retries=0, timeout=30s)...")
    t0 = time.monotonic()
    try:
        resp = llm.invoke("Responda só com a palavra: ok")
        elapsed = time.monotonic() - t0
        print(f"SUCESSO em {elapsed:.1f}s. Resposta: {resp.content!r}")
    except Exception as exc:
        elapsed = time.monotonic() - t0
        print(f"ERRO REAL após {elapsed:.1f}s: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
