"""Reanálises pré-defesa (protocolo aprovado em `protocolo_reanalise_pre_defesa.md`,
dezembro de 2026) -- módulos ADITIVOS, paralelos ao pipeline Stage 6 existente
(`src/evaluation/stage6_*`), que implementam a comparação principal por
cobertura equivalente com seleção própria da CNN, a triagem com indeterminado
como encaminhamento, e o ROC/AUC com denominadores compatíveis.

Nenhum módulo aqui modifica dado histórico, checkpoint, prompt, limiar ou
resultado já produzido -- todos leem artefatos existentes via
`src.evaluation.stage6_sources`/`stage6_operational_status` e escrevem em um
diretório de saída novo (`experiments/evaluation/reanalise_pre_defesa/`).

Estes módulos NÃO foram executados nem verificados nesta entrega (modo de
operação vigente no repositório: nenhuma execução autônoma de código) --
scripts em `scripts/run_reanalise_pre_defesa_*.py` empacotam a execução para
o pesquisador rodar e devolver os resultados reais.
"""
