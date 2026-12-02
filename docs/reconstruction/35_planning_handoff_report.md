# 35 — Report para o planejamento central da dissertação (atualizado 2026-11-21)

*Resumo executivo baseado em `docs/reconstruction/34_consolidated_dissertation_status_report.md` (relatório técnico completo, com todos os caminhos de arquivo e reconciliações). Este documento é a versão curta para repasse ao planejamento.*

## Status geral

| Frente | Status |
|---|---|
| Segmentação (DeepLabV3+-ResNet34) | **Fechada** |
| CNN (EfficientNetV2-S, baseline) | **Fechada** |
| Gemini — matriz principal (3.000 lesões, S0/S1/S2) | **Completa (100%)** |
| GPT — matriz principal (3.000 lesões, S0/S1/S2) | **Completa (100%)** |
| Qwen3-VL — complementar (300 lesões, S2) | **Completa** |
| MedGemma — complementar (300 lesões, S2) | **Completa, exceto 1 lesão** (`HAM_0007507`) sem execução de causa não esclarecida — ver abaixo |
| Análise quantitativa (6 análises, Wilson + bootstrap) | **Calculada e verificada, sem pendências de regeneração** |
| Análise qualitativa das sínteses (até 1.200 fichas) | **Primeiro rascunho assistido por IA** (18 achados candidatos) — **validação humana pendente** |
| Grad-CAM (40 mapas) | **Gerados; inspeção visual assistida por IA feita** — **validação humana pendente** |

## Correções desta rodada (documentais, sem novo cálculo exceto o item 1)

1. **MedGemma regenerado**: 22/300 lesões liam como "sem execução" por um defeito no script de leitura (não lia um log histórico de uma execução anterior em escala maior). Corrigido e regenerado: 21 passaram a ter decisão real; cobertura binária real é 30% (90/300), não 27,7%.
2. **Uma lesão do MedGemma continua sem execução, causa não esclarecida**: `HAM_0007507` nunca teve uma tentativa real registrada (só um marcador de pausa, sem retentativa, em nenhum dos dois logs). Não é "esperado" nem investigado mais a fundo — registrado como ocorrência aberta.
3. **Correção de transcrição**: sensibilidade do par GPT multiagente S2 vs. S0 é +6,25 pp (não +4,43 pp, valor que pertencia à precisão).
4. **MedGemma não tem a cobertura mais baixa do grupo** (30%, acima do GPT no mesmo subconjunto, 26,67%) — o achado robusto sobre ele é acurácia mais baixa e 180/300 respostas inválidas, não cobertura.
5. **Qualitativa e Grad-CAM atualizados**: nenhuma das duas está "não iniciada", mas nenhuma está "concluída" — ambas têm um primeiro rascunho assistido por IA, sem validação humana (`reviewer_id` vazio em todas as linhas revisadas).

Nenhuma conclusão quantitativa principal mudou por essas correções.

## Principais achados (com IC95%, 5.000 réplicas bootstrap/seed 42 onde aplicável)

- **CNN** no HAM10000 (S0): acurácia 86,7%, sensibilidade 51,0%, especificidade 89,9%. Queda de sensibilidade frente à validação interna (71,9%) é consistente com mudança de domínio entre bases — **hipótese plausível, não causa demonstrada**.
- **Organização multiagente melhora Gemini**, mas não de forma uniforme: ganho com IC excluindo zero em acurácia (+24,3 pp), precisão (+15,7 pp), especificidade (+28,0 pp) e F1 (+17,2 pp) sobre VLM-direto, **acompanhado de perda de sensibilidade** (−5,1 pp, IC também excluindo zero).
- **Efeito do contorno (S1/S2 vs. S0)** sobre a qualidade condicional da decisão: majoritariamente **sem IC excluindo zero** nesta amostra, para os dois modelos — isto é **ausência de evidência de diferença, não demonstração de equivalência** entre as condições. Em paralelo, contorno reduz mensuravelmente quantas lesões recebem decisão binária (GPT em S2: −5,5 pp de cobertura, IC excluindo zero).
- **MedGemma**: acurácia mais baixa do grupo complementar (36,7%) e 180/300 respostas fora do formato esperado — fragilidade é de qualidade/formato, não de cobertura (30%, segunda maior do grupo de 5).
- Comparações pareadas são **exploratórias**; nenhum ranking geral foi produzido (cada par usa sua própria interseção de casos, de tamanhos muito diferentes — de 10 a 2.034 lesões). Um IC que inclui zero (inclusive quando um limite toca exatamente 0,00) é ausência de evidência de diferença, nunca prova de equivalência.

## Pendências reais (nenhuma é defeito técnico)

1. **Validação humana da revisão qualitativa das sínteses** — 18 achados candidatos (de até 1.200) já propostos por IA, aguardando conferência; 12.797 fichas ainda nem foram propostas. Conferência dos exemplos e resolução de ambiguidades do primeiro lote em andamento, em paralelo.
2. **Validação humana da leitura visual do Grad-CAM** — 40 descrições visuais já propostas por IA, aguardando conferência.
3. **`HAM_0007507` (MedGemma)** — ocorrência de execução não esclarecida, registrada, sem ação proposta.

## Decisão/ação pedida ao planejamento

Nenhuma — este é um retorno de status. A análise quantitativa está pronta para entrar em Resultados/Discussão da dissertação. As pendências acima são de validação, não de execução — os dados e as propostas já existem, falta a conferência humana.
