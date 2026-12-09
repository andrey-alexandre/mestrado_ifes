# Auditoria comparada: implementação/execução vs. texto da dissertação

Documentos de referência: `Dissertacao_Andrey_Revisada.pdf` (104 páginas; paginação "PDF" = posição no arquivo, "impressa" = numeração do texto) e `Feedback_Pre_Defesa_Plano_de_Acoes.md`.

Nenhum código, prompt, parâmetro, resultado ou texto da dissertação foi alterado. Nenhum experimento ou chamada a modelo foi executado nesta auditoria. Todas as evidências de código foram levantadas no HEAD atual do repositório (branch `feature/inspection`); evidências de execução vêm de artefatos salvos (JSON de resultados, logs `call_log_main.jsonl`, manifestos com hash, relatórios em `docs/reconstruction/`). As duas fontes são distinguidas explicitamente em cada achado.

**Conclusão geral antecipada:** ao contrário da hipótese inicial de que o texto poderia estar errado (contorno vermelho, temperatura), a verificação mostrou o oposto na maior parte dos pontos: o Apêndice A (p. 92) e o Capítulo 4 já descrevem o código e a execução reais com bastante fidelidade — inclusive admitindo lacunas de registro ("as respostas gravadas não confirmam o valor efetivamente aplicado pelo provedor"). As divergências reais encontradas são, majoritariamente, entre os **prompts implementados e os protocolos clínicos originais** (ABCD/Menzies/Seven-Point) — já sinalizadas pelo orientador em C14 — e não entre o texto e o código. Achados novos desta auditoria: uma lacuna de *enforcement* do hash do checkpoint da CNN, uma rota alternativa de síntese não utilizada na execução final, e uma mudança de código (`call_mechanism_version`) ocorrida no meio da janela de execução.

---

## F01 — Contorno vermelho é a entrada real dos agentes (S1/S2), não apenas ilustração de figura

**Afirmação da dissertação (p. 48, p. 92):** "S1 sobrepõe à imagem o contorno da máscara de referência. S2 sobrepõe o contorno da máscara predita... O código `src/multiagent/presentation.py` desenha apenas os contornos externos, em vermelho RGB (255,0,0)... O executor abre o PNG da condição em RGB e entrega a imagem ao modelo como JPEG em Base64."

**Comportamento identificado:** O executor (`scripts/run_full_scale_vlm_matrix.py:483-496`, `_load_condition_image`) lê o PNG já preparado (`path_s0`/`path_s1`/`path_s2` do manifesto `s0_s1_s2_preparation_manifest.csv`) e o envia à API — o contorno foi gravado estaticamente no arquivo *antes* das chamadas, pela função `draw_contour` de `presentation.py`. Não há redesenho "ao vivo" nem uso de imagem diferente para figura vs. inferência.

**Evidências:**
- `experiments/multiagent/s0_s1_s2_preparation_results.json`: 3000 S0, 3000 S1, 2994 S2 (6 com `mascara_predita_vazia`).
- `experiments/segmentation/s2_mask_generation_results.json:7`: `"threshold": 0.5`.
- `src/multiagent/presentation.py:71-80`: `CONTOUR_COLOR_RGB=(255,0,0)`, espessura 3px, `RETR_EXTERNAL`/`CHAIN_APPROX_SIMPLE`/`LINE_8`.
- `scripts/run_full_scale_vlm_matrix.py:483-496` lendo arquivo de disco por condição.
- `call_log_main.jsonl` (Gemini) com 21.573 registros `"condition":"s0"` e 17.266 `"condition":"s1"`, confirmando que as três condições rodaram de fato na matriz avaliada.

**Situação:** correspondência confirmada. A lembrança do pesquisador (contorno só para ilustração) estava **incorreta**; o texto da dissertação já descrevia a situação real corretamente.

**Correção necessária:** nenhuma no texto. Nenhuma consequência para comentários do orientador (C15 já trata do efeito do contorno como entrada real, não como figura).

---

## F02 — Instrução "imagem segmentada" idêntica nas três condições, sem aviso sobre o contorno artificial

**Afirmação da dissertação (p. 48):** "As instruções dos quatro papéis descrevem a entrada como 'imagem segmentada' nas três condições e não identificam o contorno vermelho como uma sobreposição artificial."

**Comportamento identificado:** confirmado literalmente. `src/agents/agents.py` linhas 395, 474, 553, 627 (ABCD, Menzies, SPCL, Summary) usam a mesma frase: "Você recebe a imagem segmentada da lesão acima, que realça os contornos e características internas da lesão" — inclusive em S0, onde não existe contorno algum.

**Evidências:** `src/agents/agents.py:395,474,553,627`; mesmos prompts confirmados em uso nas três condições pelos logs citados em F01.

**Situação:** correspondência confirmada (texto preciso).

**Correção necessária:** nenhuma no texto. Consequência para o orientador: sustenta diretamente C15 ("instrução incorreta em S0") — a divergência é do **experimento**, já corretamente descrita no texto, não do texto em si.

---

## F03 — Qualidade JPEG e redimensionamento não registrados

**Afirmação da dissertação (p. 92):** "A qualidade JPEG efetiva e os redimensionamentos internos dos provedores não foram registrados."

**Comportamento identificado:** `src/models/model.py:79-92` (`convert_to_base64`) chama `pil_image.save(buffered, format="JPEG")` sem parâmetro de qualidade (default do Pillow, ~75), e nenhum valor é logado em `src/` ou `experiments/`.

**Situação:** correspondência confirmada — o texto já admite exatamente essa lacuna, em vez de afirmar um valor que não existe no código.

**Correção necessária:** nenhuma.

---

## F04 — Temperatura 0,7 nos agentes diagnósticos: default de classe não sobrescrito, não valor digitado na chamada

**Afirmação da dissertação (p. 92):** "Na rota de código identificada, os construtores dos papéis diagnósticos usam temperatura 0,7 para Gemini e GPT... Esses valores descrevem a configuração no código. As respostas gravadas não confirmam o valor efetivamente aplicado pelo provedor em cada chamada."

**Comportamento identificado:** `src/agents/agents.py:353,435,514` (`ABCDDiagnosticAgent`, `MenziesDiagnosticAgent`, `SPCLDiagnosticAgent`) declaram `temperature: float = 0.7` como default de `__init__`. No caminho real de execução (`scripts/run_full_scale_vlm_matrix.py:591` → `vlm_direct.run_multiagent_role_call`, linha 751), o argumento `temperature` **não é passado** na instanciação — ou seja, 0,7 é um default não sobrescrito, nunca um valor explícito na chamada. Nenhum log (`call_log_main.jsonl`) registra temperatura, generation-config ou metadado de amostragem devolvido pelo provedor.

**Evidências:** `src/agents/agents.py:353,435,514`; `src/multiagent/vlm_direct.py:747,751`; schema `CallRecord` em `vlm_direct.py` sem campo de temperatura.

**Situação:** correspondência confirmada entre texto e código/execução. O texto já é preciso ao dizer que é "configuração no código", não confirmação de aplicação pelo provedor — essa é exatamente a distinção que esta auditoria também não conseguiu superar (ver item de evidências ausentes).

**Nota relevante para esta conversa:** a crença do pesquisador de que "sempre declaramos temperatura 0" está **desatualizada/incorreta** para os quatro agentes de diagnóstico+síntese multiagente — a mudança para 0 mencionada (feita no Mac, não commitada) ainda não existe neste repositório e, mais importante, **não existiu durante a execução que gerou os resultados da dissertação** (novembro de 2026). Uma eventual correção de default feita agora não teria efeito retroativo sobre os dados já coletados.

**Correção necessária:** nenhuma no texto. Isto confirma — não invalida — C25 do orientador.

---

## F05 — Síntese/VLM-direto a temperatura zero: confirmado para a rota usada; existe rota alternativa não utilizada

**Afirmação da dissertação (p. 92):** "As funções de síntese e VLM-direto passam temperatura zero para essas APIs."

**Comportamento identificado:** confirmado para a rota efetivamente usada na matriz final — `vlm_direct.py:201-213` (`_build_direct_llm`) passa `temperature=0` explicitamente, usado tanto por `run_vlm_direto_call` quanto por `run_summary_role_call_official_decision_contract` (linha 822-852), chamada em `run_full_scale_vlm_matrix.py:582`.

**Ressalva não mencionada no texto (mas que não afeta a execução já feita):** existe uma segunda classe de síntese, `SummaryAgent` (`agents.py:586-602`, default `temperature=0.7`), usada por `run_multiagent_role_call` (`vlm_direct.py:747`, sem override → 0,7) e por `scripts/run_pipeline.py`/`build_graph` (lê `cfg["llm"]["temperature"]` de `config/config.yaml`, valor 0). Essa rota alternativa **não foi usada** para gerar a matriz de 3.000 lesões (confirmado pelo código do executor), mas coexiste no repositório.

**Situação:** correspondência confirmada para a rota executada; achado adicional (não solicitado pelo orientador) de uma rota de código paralela que, se um leitor do repositório tentar reproduzir "a função de síntese" lendo apenas `agents.py`, pareceria contradizer o texto.

**Correção necessária:** nenhuma correção é exigida (o texto não afirma que toda função de síntese do repositório usa zero — afirma isso da rota identificada). Sugestão de precisão editorial opcional: uma nota de rodapé no Apêndice A esclarecendo que `SummaryAgent` (classe genérica, não usada na matriz final) tem default 0,7, para evitar confusão de um leitor que explore o código.

---

## F06 — Mudança de código durante a janela de execução (`call_mechanism_version`)

**Comportamento identificado:** um registro do Gemini em `call_log_main.jsonl` timestampado `2026-11-18T08:28:11Z` (papel `diagnostic_menzies`) carrega `"call_mechanism_version": "ollama_stream_deadline_real_cancel_2026_11_17"` — valor que o código atual (pós-commit `913cca2`, "call_mechanism_version so para Ollama") jamais atribuiria a um modelo não-Ollama. Isso prova que a lógica de gating desse campo mudou **durante** a janela de execução (commits `8cd1330` 2026-11-16 19:25 → `913cca2` 2026-11-18 11:04).

**Evidências:** `src/multiagent/vlm_direct.py` histórico git (`8cd1330`, `65a9ba1`, `1c78fad`, `913cca2`); registro específico em `call_log_main.jsonl` anterior à correção.

**Comportamento encontrado apenas no código atual vs. execução:** a lógica de temperatura (`_build_llm`, `_build_direct_llm`) não foi tocada nesses commits (confirmado via `git log -p`), então os valores de temperatura provavelmente se mantiveram estáveis — mas a premissa de que "a rota de código identificada" foi homogênea durante toda a execução **não é totalmente sustentada** para outros aspectos do executor (aqui, um campo de metadado, não um parâmetro de modelo).

**Situação:** divergência confirmada, mas de baixo impacto — afeta apenas rastreabilidade de metadado (`call_mechanism_version`), não o resultado de classificação em si, até onde verificado.

**Correção necessária:** nenhuma correção retroativa de dado é recomendada; se o texto vier a detalhar granularmente o `call_mechanism_version`, registrar que esse campo teve uma correção de código em 2026-11-18 em meio à execução.

---

## F07 — Hash do checkpoint da CNN: registrado, mas não verificado de forma bloqueante na execução

**Afirmação da dissertação (p. 47):** "O checkpoint selecionado foi identificado por hash criptográfico (SHA-256), condição de uso em qualquer execução subsequente."

**Comportamento identificado:** o hash (`42c385a3...`) é de fato registrado e consistente entre `docs/reconstruction/29_cnn_stage3_full_closure_s0_eval.md` e `experiments/cnn_baseline/s0_ham10000_eval/s0_cnn_eval_report.md`. Porém, `scripts/run_cnn_s0_ham10000_eval.py:125,154` **não verifica** o checkpoint carregado contra esse hash fixo com interrupção obrigatória (`SystemExit`) — ao contrário do manifesto da amostra de 3.000 lesões, que **é** verificado de forma bloqueante (linhas 50-88). O próprio help do CLI documenta isso: "Registrado no relatório para auditoria; não verificado contra um valor fixo (ainda não congelado em doc)."

**Evidências:** `scripts/run_cnn_s0_ham10000_eval.py:50-88` (enforcement da amostra) vs. `:125,154` (apenas registro do checkpoint); texto do `--checkpoint-sha256` help.

**Situação:** divergência confirmada (parcial) entre o texto ("condição de uso") e o grau de garantia real no código (registro pós-hoc, não pré-condição bloqueante). Não há evidência de que um checkpoint errado tenha sido de fato usado — apenas que o mecanismo de proteção é mais fraco do que "condição de uso" sugere.

**Correção necessária:** textual — qualificar a frase para "o checkpoint é identificado e registrado por hash; a verificação bloqueante aplica-se ao manifesto da amostra, não ao arquivo de checkpoint em si" (ou reforçar o enforcement no código, fora do escopo desta auditoria, que não recomenda nova execução).

**Consequência para comentários do orientador:** nenhuma — C12 trata de ROC/AUC/pontos de operação, não da integridade do checkpoint; este achado é adicional e de baixo risco, já que os valores salvos (epoch 19, AUC≈0,857) são consistentes entre todos os artefatos encontrados.

---

## F08 — ABCD: "8 quadrantes" no prompt (dissertação e código coincidem; ambos divergem do protocolo clínico)

**Afirmação da dissertação (p. 48):** "O agente ABCD pontua assimetria, bordas, cores e estruturas com pesos de 1,3, 0,1, 0,5 e 0,5, respectivamente... No ABCD, são 8 segmentos (octantes), não '8 quadrantes'" (comentário do orientador, C14, p. 50).

**Comportamento identificado:** `src/agents/agents.py:407,415` — prompt usa literalmente "Divida a imagem em 8 quadrantes de ângulos iguais" e os pesos/limiares (1,3/0,1/0,5/0,5; 4,75/5,45) batem exatamente com o texto.

**Situação:** correspondência confirmada entre texto e código (ambos dizem "quadrantes"); a divergência real é entre o **prompt implementado** e o **protocolo clínico ABCD original** (que usa octantes), já identificada pelo orientador em C14.

**Correção necessária:** textual na metodologia, conforme já encaminhado por C14 (tabela protocolo-original vs. prompt implementado); **não** alterar o prompt retroativamente, pois isso mudaria o experimento.

---

## F09 — Menzies: "linhas ramificadas" em vez de "rede alargada", e categoria "suspeita" inexistente no protocolo original

**Comportamento identificado:** `src/agents/agents.py:488` — o 9º critério positivo do prompt é "Linhas ramificadas", não "rede alargada" (broadened network) como no método original. Além disso, linha 494 introduz uma saída de 3 vias (melanoma / suspeita / benigna) condicionada à presença parcial de critérios negativos — o método Menzies original é binário (qualquer critério negativo presente já exclui melanoma, sem categoria intermediária).

**Situação:** divergência confirmada entre o prompt implementado e o protocolo clínico publicado — exatamente como descrito em C14. O texto da dissertação (p. 48) descreve corretamente "avalia critérios positivos e negativos" sem alegar fidelidade ao Menzies original nesse ponto específico; a lacuna de detalhamento é editorial, não um erro factual.

**Correção necessária:** textual — explicitar na metodologia a tabela comparativa protocolo-original vs. prompt (C14), sem reexecutar o experimento.

---

## F10 — Seven-Point Checklist: rede pigmentar mal rotulada, estrias ausentes, limiar 3 (não 1)

**Comportamento identificado:** `src/agents/agents.py:559` usa "Padrão de pigmentação atípico" (vago) como critério maior (2 pontos), enquanto "Padrão de retículo irregular" aparece separadamente como critério menor (linha 563) — o verdadeiro critério maior do protocolo (rede pigmentar atípica) não está claramente rotulado como tal. As "estrias irregulares" não aparecem entre os sete atributos (linhas 559-566). O limiar de suspeição usado é 3 (linha 568), correspondendo à versão original de Soyer et al., não ao limiar 1 da versão revisada de Argenziano et al. (2011) citada no texto.

**Situação:** divergência confirmada em três pontos, todos consistentes com C14. O texto (p. 48-49) não afirma fidelidade total ao protocolo revisado — mas cita Argenziano et al. (2011) na fundamentação sem declarar que o limiar implementado é o da versão de 1998. Esse é o único ponto, dentre os prompts, em que a citação bibliográfica cria uma expectativa de fidelidade que o prompt não cumpre.

**Correção necessária:** textual — declarar explicitamente qual versão do protocolo foi implementada (limiar 3) e não atribuir a citação de Argenziano et al. (2011) à regra de decisão realmente usada. Já encaminhado por C14.

**Consequência para comentários do orientador:** reforça C14 com evidência de código linha a linha; nenhuma correção de comentário do orientador é necessária — ele identificou a divergência corretamente a partir da leitura do texto e dos resultados (Tabela 26), sem acesso ao código, e a auditoria confirma que ele estava certo.

---

## F11 — Treino, checkpoint e limiar da CNN: confirmados por artefatos salvos

**Afirmação da dissertação (p. 47):** hiperparâmetros, split BCN20000 (2.861/9.912 treino, 715/2.501 validação), checkpoint época 19 (AUC≈0,857), limiar de Youden 0,0811 (sens. 0,719/espec. 0,848/Youden 0,567), avaliação no HAM10000 (126 VP, 121 FN, 278 FP, 2.475 VN; sens. 0,510/espec. 0,899).

**Comportamento identificado:** todos os valores batem exatamente com artefatos salvos independentes do código atual:
- `experiments/cnn_baseline/training/config.json` e `checkpoint_selection.json`: epochs=20, batch=32, lr=1e-4, AdamW, BCEWithLogitsLoss, flip p=0,5 só treino; época selecionada 19, AUC-ROC val=0,8568916847041848.
- `experiments/cnn_baseline/bcn20000_split_results.json`: 2861/715 lesões.
- `experiments/cnn_baseline/training/threshold_selection.json`: limiar 0,08107660710811615, sens. 0,71875, espec. 0,8477922077922078, Youden 0,5665422077922078, calculado só sobre 2.501 imagens/715 lesões de validação interna (576 melanoma/1.925 não-melanoma).
- `docs/reconstruction/29_cnn_stage3_full_closure_s0_eval.md`: matriz de confusão idêntica à do texto, sensibilidade 0,510121 (126/247), especificidade 0,899019 (2475/2753).
- Código (`run_cnn_s0_ham10000_eval.py:103-146`) apenas **lê** o limiar pré-computado, nunca recalcula com dados do HAM10000 — confirma "o HAM10000 não foi utilizado para ajustar o limiar em nenhuma etapa".

**Situação:** correspondência confirmada em todos os valores, por artefato de execução independente do código atual (não apenas recomputável a partir do HEAD).

**Correção necessária:** nenhuma.

---

## F12 — Wilson/bootstrap: metodologia confirmada no código; execução específica não auditada em detalhe

**Afirmação da dissertação (p. 51):** Wilson fechado (sem correção de continuidade, estimativa pontual = proporção observada) para cobertura/acurácia/etc.; bootstrap percentílico (5.000 réplicas, semente 42, estratificado por `dx`, mesma lista reamostrada reutilizada entre sistemas/condições) para F1 e diferenças pareadas.

**Comportamento identificado:** confirmado no código atual — `src/evaluation/stage6_wilson.py:44,60-91` (Wilson fechado, ponto = observado), `src/evaluation/stage6_bootstrap_ci.py:34-66` (`N_REPLICAS=5000`, `BOOTSTRAP_SEED=42`, `MIN_VALID_REPLICAS=4750`, percentil linear), `src/evaluation/stage6_bootstrap.py:27-51` (reamostragem estratificada por categoria, lista única reutilizada).

**Situação:** evidência insuficiente para classificar como "confirmado por log de execução" — o comportamento é confirmado no código-fonte da pipeline de avaliação, mas não foi localizado (nesta auditoria) um artefato de saída específico da rodada real que grave a semente/réplicas efetivamente usadas (ex.: `experiments/evaluation/.../metadados_reproducao.json` não foi inspecionado em profundidade). Trata-se de código determinístico (semente fixa), então a reprodutibilidade formal é alta, mas a auditoria não fechou esse elo.

**Correção necessária:** nenhuma no texto; recomenda-se, como item de evidência ausente, localizar/anexar o metadado de reprodução da rodada final para fechar esse elo (ver seção de evidências ausentes).

---

## F13 — Agente crítico / RAG: ausente, consistente com o texto

**Comportamento identificado:** busca por `critical_review|RAG|retrieval` em `src/` não retornou nenhuma ocorrência. Nenhum componente de crítica ou recuperação aumentada está ativo no pipeline avaliado.

**Situação:** correspondência confirmada — o texto (p. 48-49) descreve apenas três agentes diagnósticos independentes e um sumarizador, sem mencionar crítico ou RAG.

**Correção necessária:** nenhuma.

---

## F14 — Amostra congelada de 3.000 lesões: hash verificado de forma bloqueante

**Comportamento identificado:** `docs/reconstruction/10_frozen_sample_registry.md:8` registra SHA-256 `32bbd1b3...`, idêntico ao `REGISTERED_SAMPLE_MANIFEST_SHA256` hard-coded em `scripts/run_cnn_s0_ham10000_eval.py:50-51`, com `SystemExit` em caso de divergência (linhas 72-88).

**Situação:** correspondência confirmada, e com garantia mais forte do que a do checkpoint da CNN (contraste direto com F07).

**Correção necessária:** nenhuma.

---

## Síntese agrupada

### 1. Correções exclusivamente textuais
- **F07**: qualificar "condição de uso em qualquer execução subsequente" para refletir que apenas o manifesto da amostra é verificado de forma bloqueante; o checkpoint é registrado, não enforced.
- **F10**: declarar explicitamente que o limiar implementado no SPCL é o da versão original (3), não o da versão revisada citada (Argenziano et al., 2011, limiar 1).
- **F05** (opcional, baixo risco): nota esclarecendo a existência de uma classe `SummaryAgent` genérica (default 0,7) não utilizada na matriz final, para evitar confusão de um leitor do repositório.

### 2. Problemas que exigem reanálise dos resultados existentes
Nenhum novo identificado por esta auditoria além dos já levantados no feedback pré-defesa (C12, C15, C16, C18) — este relatório **confirma** a base factual desses comentários (contorno como entrada real, instrução incorreta em S0, abstenção não neutra), mas não acrescenta novo requisito de reanálise.

### 3. Questões que exigiriam novos experimentos
Nenhuma. Os prompts ABCD/Menzies/SPCL (F08-F10) divergem do protocolo clínico original, mas corrigi-los agora mudaria o experimento, conforme já determinado em C14 e nas diretrizes desta tarefa — a recomendação é documentar a divergência, não reexecutar.

### 4. Comentários do orientador afetados por descrições incorretas
Nenhum. Todos os comentários cruzados nesta auditoria (C14, C15, C25) se confirmaram **corretos e bem fundamentados** a partir da leitura do texto e dos resultados — nenhum deles decorre de uma descrição incorreta do texto. Pelo contrário: o Apêndice A (p. 92) já antecipa boa parte da auditoria que o orientador pediu implicitamente.

### 5. Evidências ausentes e arquivos mínimos necessários
- Confirmação de aplicação real da temperatura pelo provedor por chamada — **inexistente em qualquer log**; os provedores (Gemini, OpenAI) não ecoam esse parâmetro na resposta. Não há arquivo que resolva isso; é uma limitação estrutural, não uma lacuna de documentação.
- Log por-caso da geração dos contornos S1/S2 (hoje só há contagens agregadas em `s0_s1_s2_preparation_results.json`) — útil para confirmar que os parâmetros de desenho (cor/espessura) foram idênticos em todas as 2.994+3.000 imagens, não apenas no código que presumivelmente gerou todas.
- Metadado de reprodução específico da rodada de bootstrap/Wilson da análise final (semente, nº de réplicas efetivamente gravado em artefato de saída da análise, não apenas no código-fonte) — para fechar o elo de F12.
- Qualidade JPEG e eventual redimensionamento interno aplicado pelos provedores — reconhecidamente irrecuperável (F03), já declarado como lacuna no próprio texto.
