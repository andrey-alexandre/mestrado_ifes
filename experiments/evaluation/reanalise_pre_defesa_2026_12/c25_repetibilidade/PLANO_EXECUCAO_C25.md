# Plano de execução C25 — repetibilidade (Gemini multiagente S2, 100 lesões, 3 execuções)

Este diretório é gerado por `scripts/run_reanalise_pre_defesa_c25_prep.py`
(amostragem + orçamento aproximado) e documenta a execução proposta --
**nenhuma chamada de API foi feita nesta entrega**. C19 não é afetado
(este estudo não envolve novos julgadores/avaliação humana).

## 1. Arquivos desta pasta

- `c25_manifesto_100_lesoes.csv` — as 100 lesões sorteadas (50 melanoma +
  50 não-melanoma via Hamilton), colunas compatíveis com
  `--subset-manifest` do executor já existente
  (`scripts/run_full_scale_vlm_matrix.py`).
- `c25_universo_elegivel_com_probabilidades.csv` — TODAS as lesões
  elegíveis (manifesto principal, S2 disponível), com probabilidade de
  inclusão, para ponderação por estrato se necessário (protocolo seção
  11, último parágrafo).
- `c25_registro_amostragem.json` — semente, assentos de Hamilton por
  `dx`, contagens de elegíveis.
- `c25_orcamento_aproximado.json` — proxies de latência/tamanho de texto
  a partir do histórico; **sem token/custo real** (ver seção 3).

## 2. Comandos propostos (reusar o executor existente, NÃO reimplementar)

`scripts/run_full_scale_vlm_matrix.py` já suporta `--scope
local_s2_subset`, que restringe a execução a **só multiagente S2** (nunca
S0/S1/direto) para um `--subset-manifest` arbitrário -- exatamente o
desenho aprovado em C25. Rodar 3 vezes, cada uma em um `--output-dir`
NOVO e distinto (nunca reaproveitar pareceres entre execuções -- a
resumption do executor só olha o log dentro do próprio `--output-dir`):

```
python scripts/run_full_scale_vlm_matrix.py --mode plan --scope local_s2_subset --model-tag gemini-3.1-flash-lite --subset-manifest experiments/evaluation/reanalise_pre_defesa_2026_12/c25_repetibilidade/c25_manifesto_100_lesoes.csv --output-dir experiments/evaluation/reanalise_pre_defesa_2026_12/c25_repetibilidade/execucao_1

# conferir o plano impresso (n_lesions_in_manifest == 100, pareamento CNN/manifesto ok)
# só então:
python scripts/run_full_scale_vlm_matrix.py --mode execute --scope local_s2_subset --model-tag gemini-3.1-flash-lite --subset-manifest experiments/evaluation/reanalise_pre_defesa_2026_12/c25_repetibilidade/c25_manifesto_100_lesoes.csv --output-dir experiments/evaluation/reanalise_pre_defesa_2026_12/c25_repetibilidade/execucao_1
```

Repetir trocando `execucao_1` por `execucao_2` e `execucao_3` -- mesmo
manifesto, mesmo model-tag, output-dir diferente. Não rodar as três em
paralelo sem confirmar antes que isso não introduz nenhuma forma de
cache/reaproveitamento entre diretórios (o código não foi auditado nesta
entrega quanto a isso -- confirmar lendo o script antes de paralelizar).

**Bloqueio para o planejamento, não decidido aqui:** confirmar se
`--model-tag gemini-3.1-flash-lite` aponta hoje para a MESMA revisão de
API usada na matriz histórica, ou se o provedor já substituiu o
identificador/revisão (a dissertação já registra, Apêndice A, que
revisões de API não são imutáveis). Se o identificador não resolver mais
para o mesmo modelo, isto é um bloqueio a reportar ao planejamento antes
de prosseguir -- não substituir por um modelo "equivalente" sem decisão.

## 3. Lacuna de orçamento real (não resolvida nesta entrega)

`src/multiagent/vlm_direct.py::CallRecord` **não loga token, custo ou
preço em nenhuma chamada histórica** -- só `elapsed_s` (latência) e o
texto bruto da resposta. `c25_orcamento_aproximado.json` usa latência e
contagem de CARACTERES (não tokens) do histórico como proxies
explicitamente aproximados. Antes de autorizar a API:

1. Verificar as tarifas vigentes de `gemini-3.1-flash-lite` (entrada,
   saída, e tokens/custo de imagem) na documentação atual do provedor --
   não presumir a partir do identificador histórico.
2. Preencher os campos `None` em `c25_orcamento_aproximado.json`
   (`campos_a_preencher_pelo_pesquisador_antes_da_api`).
3. Confirmar a política de retentativa histórica (quantas tentativas por
   falha técnica) -- se não puder ser recuperada com confiança, é
   bloqueio a reportar, não substituição silenciosa.

## 4. Orçamento nominal de chamadas (protocolo seção 11)

100 lesões × 3 execuções × 4 papéis (3 diagnósticos + 1 síntese) = **1.200
chamadas de papel antes de retentativas**. Falhas técnicas podem elevar o
número real -- registrar tentativas reais e não assumir que 1.200 é o
teto.
