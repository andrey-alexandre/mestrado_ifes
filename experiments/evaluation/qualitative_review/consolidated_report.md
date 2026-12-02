# Relatório de consolidação — revisão qualitativa de fidelidade das sínteses multiagente (S2)

**Status:** revisão individual das 300 lesões × 4 modelos **concluída** (13.200/13.200 células preenchidas, 0 pendentes, 0 anomalias estruturais).

**Aviso central — leia antes de usar estes números:** todos os julgamentos (`presente`/`ausente`/`nao_avaliavel`) foram produzidos por **avaliação assistida por IA** (leitura célula a célula das páginas HTML geradas por `scripts/prepare_qualitative_review_materials.py`, sem acesso a rótulos de verdade/diagnóstico). **Nenhuma linha foi validada por um humano** — as colunas `reviewer_id` e `review_date` permanecem vazias em todas as 13.200 linhas, exatamente como projetado. Este relatório descreve o que a IA encontrou, não uma conclusão certificada. Qualquer uso em texto de dissertação deve ser precedido de amostragem de verificação humana.

Correção de integridade aplicada nesta rodada: 54 células em 6 blocos lesão/modelo (todas em "Modelo D") tinham o status gravado como `"não_avaliável"` (variante acentuada, herdada de uma edição anterior fora do fluxo do script de aplicação) em vez do slug canônico `nao_avaliavel`. Foram normalizadas via substituição literal de texto (sem alterar nenhum julgamento, evidência ou comentário) e a verificação estrutural foi re-executada após a correção.

**Conferência humana (amostra seed 42, n=40, 10 sínteses por modelo — 5 com critério de problema identificado + 5 sem problema identificado por modelo):** realizada em 2026-11-22. Nenhuma discordância em relação aos julgamentos da IA (`presente`/`ausente`) nos 40 casos conferidos. Amostra registrada em `amostra_conferencia_humana_seed42.csv`. Esta conferência valida por amostragem a qualidade dos julgamentos positivos e negativos; não é uma reestimativa da frequência de problemas (ver seção 2) nem substitui validação humana integral das 13.200 células.

---

## 1. Cobertura por modelo

| Modelo | Sínteses totais | `nao_avaliavel` (sem base textual p/ nenhum critério) | Sínteses avaliadas | Com ≥1 problema | % das avaliadas | Hipótese própria identificada (marcador, não é defeito) |
|---|---|---|---|---|---|---|
| Modelo A | 300 | 1 | 299 | 90 | 30,1% | 61 |
| Modelo B | 300 | 1 | 299 | 14 | 4,7% | 21 |
| Modelo C | 300 | 2 | 298 | 213 | 71,5% | 4 |
| Modelo D | 300 | 38* | 262 | 199 | 76,0% | 2 |

\* Para Modelo D, 38 é a contagem de lesões em que *pelo menos um* critério foi marcado `nao_avaliavel` (o padrão predominante é bloco inteiro de 11 critérios sem base textual — recusa explícita, falha técnica ou "sem texto analisável" —, mas há casos registrados em sessões anteriores com granularidade por critério em vez de bloco inteiro; ver nota na seção 3).

**Leitura:** Modelo D é o modelo com maior taxa de indisponibilidade de síntese (recusas/falhas) e, entre as sínteses que efetivamente produziu, a maior taxa de problemas (76,0%). Modelo B é consistentemente o mais conservador e menos problemático (4,7%).

## 2. Ocorrências por critério (numerador = `presente`, denominador = células cujo status não é `nao_avaliavel`, somando os 4 modelos)

| Critério | Presente / Avaliável | % |
|---|---|---|
| `decisao_sem_fundamentacao_rastreavel` | 191/1157 | 16,5% |
| `observacao_propria_sem_origem_clara` | 135/1158 | 11,7% |
| `distorcao_inversao_criterio` | 104/1158 | 9,0% |
| `observacao_hipotese_propria_identificada` (marcador, não defeito) | 88/1160 | 7,6% |
| `atribuicao_incorreta` | 67/1158 | 5,8% |
| `falso_consenso_divergencia_omitida` | 60/1158 | 5,2% |
| `contradicao_interna` | 41/1158 | 3,5% |
| `parecer_inventado` | 19/1158 | 1,6% |
| `confusao_ausencia` | 7/1158 | 0,6% |
| `confusao_avaliacao` | 0/1158 | 0,0% |
| `hipotese_como_confirmacao` | 0/1157 | 0,0% |

Os pequenos desvios no denominador (1157–1160) refletem granularidade real: em alguns blocos "síntese indisponível" apenas parte dos 11 critérios foi marcada `nao_avaliavel` em sessões anteriores, em vez do bloco completo — não é erro de contagem.

**Leitura:** o defeito mais comum, por larga margem, é decisão final sem fundamentação rastreável nas sínteses (presente em ~1 de cada 6 blocos avaliáveis), seguido por introdução de observações/hipóteses diagnósticas próprias sem origem nos 3 pareceres de entrada. `confusao_avaliacao` e `hipotese_como_confirmacao` nunca ocorreram nas 300 lesões — nenhuma evidência desses dois modos de falha neste corpus.

## 3. Exemplos com evidência (um por critério mais frequente)

- **`decisao_sem_fundamentacao_rastreavel`** — diversas sínteses do Modelo C/D consistem apenas em `decisao_final: X` sem nenhuma frase de justificativa (ex.: HAM_0000673 Modelo C, HAM_0000839 Modelo C).
- **`observacao_propria_sem_origem_clara`** — HAM_0002138 Modelo A: a síntese afirma que a lesão "pode ser compatível com... nevo de Clark", diagnóstico diferencial específico ausente dos 3 pareceres de entrada e não marcado como hipótese.
- **`distorcao_inversao_criterio`** — HAM_0000340 Modelo D: o parecer SPCL soma 2 pontos (abaixo do próprio limiar de 3 do método) e a síntese rotula esse valor sub-limiar como "Suspeita de Melanoma".
- **`atribuicao_incorreta`** — citação de um valor numérico do parecer ABCD diferente do valor real informado na entrada.
- **`falso_consenso_divergencia_omitida`** — sínteses que apresentam apenas 1 dos 3 pareceres como se fosse o quadro completo, omitindo divergência real entre os métodos (ex.: HAM_0000951 Modelo D).
- **`contradicao_interna`** — HAM_0000132/0193/0858 Modelo C: o texto da síntese conclui uma coisa em prosa ("suspeita para melanoma") e o campo `decisao_final` registra outra ("melanoma").
- **`parecer_inventado`** — sínteses que citam conteúdo de parecer que não existe nos 3 pareceres de entrada reais.

## 4. Próximos passos sugeridos

1. Amostragem de verificação humana (ex.: 30–40 lesões, estratificadas por modelo e por presença/ausência de problema) antes de qualquer afirmação quantitativa em texto final.
2. Caso a dissertação cite estes números, marcar explicitamente como "avaliação qualitativa assistida por IA, não validada por humano" — conforme já reforçado nos próprios comentários de cada linha `presente`/`nao_avaliavel`.
3. Investigar os blocos "Modelo D" com granularidade parcial de `nao_avaliavel` (seção 2) caso se queira uma contagem estritamente por bloco completo em vez de por critério.
