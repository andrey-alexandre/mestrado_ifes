# 36 — Levantamento: os cinco eixos da qualificação × revisão qualitativa de fidelidade (S2)

Tarefa de levantamento e proposta metodológica, não de nova revisão
manual nem de alteração de resultados concluídos
(`feedback_no_autonomous_execution`). Nada foi executado nesta entrega:
tudo abaixo vem de leitura direta de código/dados/documentação já
existentes. Nenhum arquivo foi alterado. A revisão qualitativa de 300
lesões × 4 modelos permanece intocada e concluída, com conferência
humana de 40 sínteses (`16c031e`) — este documento não a reabre.

**O que não encontrei**: nenhum arquivo deste repositório descreve
explicitamente os "cinco eixos" da avaliação de qualificação com esse
nome, nem registra uma decisão datada de abandoná-los em favor da
revisão de 10 critérios textuais. Não vou inventar essa decisão
histórica. O mais próximo que encontrei é
`docs/reconstruction/30_real_lesion_evaluation_protocol.md §1-2`: uma
mudança de protocolo (anterior à revisão qualitativa atual) que
converteu controles de fidelidade/qualidade de **pré-requisito de
aprovação manual** em **resultado reportado ao lado das métricas**. Essa
mudança é sobre os *controles sintéticos/de imagem real* dos docs
20-27, não sobre os cinco eixos da qualificação em si — trato os dois
como relacionados por tema (ambos lidam com "o que vira gate vs. o que
vira resultado"), não como a mesma decisão.

---

## 1. Correspondência dos cinco eixos com a avaliação atual

| Eixo original | O que é medido | Cobertura atual | Artefatos existentes | Lacuna | Complemento possível |
|---|---|---|---|---|---|
| **1. Conformidade estrutural** | Campos esperados presentes nas respostas dos agentes e da consolidação | **Parcial, só nível operacional** | `AgentStatus.status` (`ok`/`sem_resposta`, `src/agents/schemas.py:80-93`); `call_status`/`failure_cause`/`decision_status` por registro em `call_log_main.jsonl`; `src.evaluation.content_recovery.recover_raw_response_text` (recupera texto quando o formato de serialização quebra a extração — ver §2); `stage6_operational_status.py` | Nenhum "schema validator" per-campo (ex.: `ABCDDiagnosticAnswer.bordas` presente mas vazio/não numérico) é checado hoje; "aceito pelo schema Pydantic" ≠ "conteúdo semanticamente usável" não é distinguido em nenhum lugar | **Dimensão implementada, mas não consolidada por campo** — existe sinal operacional (ok/falha), falta granularidade por campo estrutural |
| **2. Consistência aritmética ABCD** | Recomputar escore ponderado a partir dos valores declarados e comparar ao escore informado; identificar valores imprecisos/intervalos/campos que impeçam o cálculo | **Não avaliada** | `raw_response_text` de `diagnostic_abcd` contém os 4 componentes como texto livre (`"1: motivo"`) e a própria `explicacao` do agente recomputa a soma e cita o limiar (ver exemplo real em §6) | Nenhum código em `src/evaluation` recomputa ou verifica essa aritmética — zero linhas | **Dimensão não avaliada, mas tecnicamente recuperável** sem nova inferência (parsing de texto já salvo) |
| **3. Aderência ao limiar declarado** | Coerência escore↔classificação; na versão antiga, também confrontava a decisão do sumarizador com o ABCD | **Parcialmente coberta pelos critérios textuais atuais, só do lado do sumarizador** | Critério `distorcao_inversao_criterio` da revisão atual já pegou, pontualmente, casos de limiar mal aplicado pelo *sumarizador* (ex. HAM_0000340/MedGemma, SPCL=2<3 rotulado "suspeita") — mas é amostral/qualitativo, não uma verificação sistemática dos 1.200 blocos nem dos próprios agentes ABCD/Menzies/SPCL | Nenhuma verificação sistemática de "o ABCD/Menzies/SPCL foi coerente com seu próprio limiar"; o confronto automático sumarizador×ABCD da versão antiga foi deliberadamente descartado nesta tarefa por instrução do pesquisador (sumarizador pode divergir legitimamente) | **Exige reformulação**: coerência interna de cada agente é recuperável (mesmo parsing do Eixo 2); a relação com o sumarizador deve virar tabela de concordância/divergência (Eixo 4), nunca "descumprimento" |
| **4. Concordância inter-métodos** | Classificações dos 3 protocolos e relação com a decisão do sumarizador, inclusive quando os 3 concordam | **Parcialmente coberta, só para o sumarizador/VLM-direto** | `classified_status`/`classified_status_v2` (`src/evaluation/case_status.py`, `case_status_v2.py`) e `decisao_final`/`decision_status` (`src/evaluation/explicit_decision_contract.py`) classificam a decisão final do sumarizador em positivo/negativo/indeterminado/ausente/não-reconhecido — já consolidado e usado no stage 6 | ABCD/Menzies/SPCL **não têm campo categórico de decisão** — só texto livre com o veredito embutido na `explicacao` (ex. "...inferior a 4.75, a lesão é classificada... como benigna"). Não existe tabela de unanimidade/divergência dos 3 métodos | **Dimensão parcialmente coberta** (resolvida para o sumarizador) **+ complemento possível**: extrair o veredito categórico de cada método via parsing (mesmo texto do Eixo 2/3) e montar a tabela de concordância pedida |
| **5. Calibração da incerteza** | Cruzar categorias diagnósticas declaradas com diagnóstico de referência; checar se maior suspeição ⇒ maior frequência observada de melanoma | **Não avaliada** | `dx`/`binary_target` por lesão já existem em `local_300_s2_subset_manifest.csv`; `decisao_final` (melanoma/nao_melanoma/indeterminado) já existe por modelo/lesão nos call logs oficiais | Nenhum crosstab categoria-declarada × dx real foi produzido para os 300×4; **não existe probabilidade calibrável** — só 3 categorias discretas (nunca um score 0-1 do VLM) | **Dimensão não avaliada, mas parcialmente recuperável como análise descritiva** (frequência observada por categoria) — calibração probabilística no sentido estrito não é reproduzível (ver §3, Eixo 5) |

**Resumo direto à pergunta do pesquisador**: a revisão de 10 critérios
textuais **não substituiu** os cinco eixos — ela mede uma coisa
diferente (fidelidade da *síntese* aos 3 pareceres, de um ponto de
vista de texto/narrativa) e deixou **descobertas** as dimensões 2 e 5
por completo, e parcialmente descobertas as dimensões 1, 3 e 4 (cobertas
só no nível operacional/sumarizador, não nos 3 agentes de método). Não
há evidência documental de que isso tenha sido uma decisão deliberada
de substituição — parece mais uma mudança de objeto de análise (textual
vs. numérico/categórico) que nunca foi reconciliada explicitamente
contra os cinco eixos originais.

---

## 2. Campos e fontes disponíveis (corpus das 300 lesões S2 × 4 modelos)

Fonte oficial por modelo — **já implementada e em uso** pelo gerador da
revisão qualitativa (`scripts/prepare_qualitative_review_materials.py:54-71`,
reusando `src.evaluation.stage6_sources`), não uma regra que eu inventei:

| Modelo (neutro/real) | Call log base | Reprocessamento oficial | Observação |
|---|---|---|---|
| Modelo A / Gemini (`gemini-3.1-flash-lite`) | `experiments/multiagent/full_scale_matrix/gemini-3.1-flash-lite/call_log_main.jsonl` (3.000/2.994 lesões, S0/S1/S2) | `.../reprocessing/call_log_main.decisao_final_reprocessed.jsonl` — necessário porque o `raw_response_text` do papel `summary`/`vlm_direto` é serializado como lista de dicts (`[{'type': 'text', ...}]`), o que quebrava a extração original de `decisao_final` (ver `content_recovery.py`) | `decisao_final` só é confiável via arquivo reprocessado |
| Modelo B / GPT (`gpt-5.4-nano`) | `experiments/multiagent/full_scale_matrix/gpt-5.4-nano/call_log_main.jsonl` | **nenhum** — `decisao_final`/`decision_status` já vêm `ok` direto no call log base | — |
| Modelo C / Qwen3-VL (`qwen3-vl:8b-instruct-q4_K_M`) | `experiments/multiagent/local_300_s2_subset_matrix/qwen3-vl_8b-instruct-q4_K_M/call_log_main.jsonl` | nenhum | **Atenção**: existe também `experiments/multiagent/full_scale_matrix/qwen3-vl.../` — não, na verdade não existe para Qwen (confirmado, só medgemma/gemini/gpt têm pasta em `full_scale_matrix`); não há ambiguidade para Qwen |
| Modelo D / MedGemma (`medgemma1.5:4b-it-q4_K_M`) | `experiments/multiagent/local_300_s2_subset_matrix/medgemma1.5_4b-it-q4_K_M/call_log_main.jsonl` **+ `experiments/multiagent/full_scale_matrix/medgemma1.5_4b-it-q4_K_M/call_log_main.jsonl` (histórico, complementar)** | nenhum | **CORRIGIDO (2026-11-26, execução real revelou o erro desta linha)**: a afirmação original aqui — de que o log em `full_scale_matrix/medgemma.../` era "tentativa abandonada/incompleta" e nunca deveria ser usado — estava **errada**. Esse log é incompleto na ESCALA COMPLETA (~150/2.994 em S2), mas 22 das 300 lesões do subconjunto têm sua tentativa oficial de summary/S2 **só** nele (nunca reexecutadas no log novo) — é fonte oficial COMPLEMENTAR para essas 22, confirmado em `scripts/run_final_quantitative_analysis_v2_wilson.py:100-120` (`MEDGEMMA_HISTORICAL_CALL_LOG`, `extra_call_log_paths`) e no fechamento quantitativo oficial (`docs/reconstruction/34_...md`, "Reconciliação 2026-11-20"). Sem incluir esse log extra, a contagem de decisões binárias do MedGemma fica 83/90 (faltam 7 "melanoma"). Qualquer script novo precisa concatenar os DOIS logs antes de `select_official_call_records`, nunca usar só um. |

Seleção da tentativa oficial quando há múltiplas (reexecução,
streak de falha técnica etc.): `src.evaluation.stage6_sources.select_official_call_records(rows, model_name)` — já implementada, reaproveitável sem mudança.

### Campos efetivamente salvos, por papel (`call_log_main.jsonl`, uma linha por chamada)

Comuns a todos os papéis: `model_name`, `role` (`diagnostic_abcd` / `diagnostic_menzies` / `diagnostic_spcl` / `summary` / `vlm_direto`), `condition` (`s0`/`s1`/`s2`), `lesion_id`, `image_id`, `attempt_timestamp_utc`, `elapsed_s`, `raw_response_text`, `call_status` (`ok`/outro), `failure_cause`, `classified_status`, `classified_status_v2`, `decision_status` (`ok`/`field_absent`/outro), `decisao_final` (`melanoma`/`nao_melanoma`/`indeterminado`/`None`), `decision_contract_parser_version`, campos de memória (não usados na análise).

- **`diagnostic_abcd`**: `raw_response_text` é a repr. de `ABCDDiagnosticAnswer` (`src/agents/schemas.py:7-14`) — texto livre por campo, não JSON estruturado: `assimetria="1: <motivo>"`, `bordas="4: <motivo>"`, `cor="3: <motivo>"`, `estruturas="2: <motivo>"`, `explicacao="Cálculo da soma ponderada: (1*1.3)+(4*0.1)+(3*0.5)+(2*0.5)=4.2... <4.75 → benigna"` (exemplo real, HAM_0000005/Gemini). O valor numérico de cada componente é o **primeiro número antes do `:`** — padrão observado, não uma garantia de schema.
- **`diagnostic_menzies`**: `MenziesDiagnosticAnswer` (`schemas.py:17-45`) — 7 campos positivos + 2 negativos, cada um `"0"` ou `"1"` + motivo, mesmo padrão "valor:motivo".
- **`diagnostic_spcl`**: `SPCLDiagnosticAnswer` (`schemas.py:48-58`) — 7 campos "sim"/"não" + motivo.
- **`summary`**: `raw_response_text` é texto livre (ou lista de blocos, ver Gemini) com a integração dos 3 pareceres + linha `decisao_final: <valor>` quando o contrato experimental está em vigor (`src/multiagent/experimental_decision_contract.py`) — **nem todo o corpus usa esse contrato**; quando ausente, `decisao_final=None` e só `classified_status`/`classified_status_v2` (heurística lexical, `case_status.py`/`case_status_v2.py`) ficam disponíveis.
- **Status de execução/validade**: `call_status` distingue sucesso de `falha_tecnica`; `AgentStatus` (campo `status_abcd`/`status_menzies`/`status_spcl` no `GraphState`, não serializado diretamente no call log, mas refletido em `call_status`/`failure_cause`) separa ausência de "não executado" de erro.
- **Identificação**: `model_name`+`role`+`condition`+`lesion_id`+`image_id`+`attempt_timestamp_utc` identifica uma tentativa de forma única; múltiplas tentativas reais por chave existem e são resolvidas por `select_official_call_records` (não reconstruí essa lógica — reusei a existente).
- **Categorias de incerteza**: só as 3 categorias do contrato (`melanoma`/`nao_melanoma`/`indeterminado`) ou, na ausência dele, o vocabulário de `case_status` (`POSITIVO`/`NEGATIVO`/`INDETERMINADO`/`AUSENTE`/`NAO_RECONHECIDO`). **Não existe nenhum score numérico/probabilidade salvo** para nenhum dos 4 modelos neste corpus — é 100% categórico.
- **Diagnóstico de referência (ground truth)**: `dx` (subtipo, ex. `nv`, `mel`) e `binary_target` (`melanoma`/`nao_melanoma`) em `experiments/multiagent/local_300_s2_subset/local_300_s2_subset_manifest.csv` — já existe, já é usado pela revisão qualitativa só para cegamento (nunca exposto ao revisor), disponível para crosstab do Eixo 5 sem nenhum dado novo.

**Sobre cobertura maior (fora do escopo desta entrega, só registrado como possibilidade)**: Gemini e GPT têm `full_scale_matrix` cobrindo **2.994/3.000 lesões em S2** (não só as 300) — os eixos 2-5 poderiam, em tese, ser aplicados à escala cheia para esses dois modelos. MedGemma e Qwen3-VL só têm as 300 lesões em S2 (execução local mais cara). Uma análise em escala cheia seria **assimétrica entre modelos** (2.994 vs. 300) e exigiria decisão explícita do pesquisador sobre se isso é aceitável ou se os 4 modelos devem ficar restritos às mesmas 300 lesões para comparabilidade — não assumo nenhuma das duas opções.

---

## 3. Viabilidade por eixo

### Eixo 1 — Estrutura
Distinguir, para cada registro: **(a)** `call_status=ok` (chamada não falhou), **(b)** os campos do Pydantic schema estão presentes e não vazios, **(c)** o conteúdo é semanticamente utilizável (o campo tem um número/categoria extraível no formato esperado, não só texto), **(d)** o contrato de decisão final (`decisao_final`) está presente quando aplicável. Hoje só (a) é sistematicamente registrado (`call_status`/`decision_status`); (b)-(d) nunca foram verificados em lote. A avaliação operacional (`stage6_operational_status.py`, stage 6) já mede cobertura/taxa de saída válida — um complemento aqui **não deve duplicar** essa métrica, só adicionar a granularidade por campo que falta.

### Eixo 2 — Aritmética
Fórmula e limiar **não devem ser transcritos da qualificação por suposição** — confirmados nesta sessão, por leitura direta de `explicacao` em registros reais do corpus: `soma = 1.3*assimetria + 0.1*bordas + 0.5*cor + 0.5*estruturas`, limiar `4.75` (abaixo = benigna). Isso é o que o **próprio modelo declara calcular**, não uma fórmula imposta externamente — se algum registro usar número diferente, isso em si já seria um achado do eixo, não um erro de implementação do verificador.

Categorias propostas (sem threshold de tolerância decidido — ver §4):
- **escore recomputável**: os 4 componentes têm um número isolável no início do campo (`"1: ..."` → `1`) e a `explicacao` cita um valor final comparável.
- **inconsistência aritmética**: escore recomputado ≠ escore citado na `explicacao`, ambos extraídos com confiança.
- **componente fora do domínio**: valor extraído fora do intervalo do próprio campo (`assimetria` fora de 0-2, `bordas` fora de 0-8, `cor` fora de 1-6, `estruturas` fora de 1-5 — domínios descritos no próprio `Field(description=...)` do schema).
- **componente ambíguo ou ausente**: não há número isolável no início do campo (texto começa de outra forma), ou há mais de um número plausível.
- **escore declarado ausente**: os 4 componentes existem, mas a `explicacao` não contém nenhum valor final comparável.
- **caso não avaliável**: `call_status≠ok` para o papel `diagnostic_abcd` nesse registro — nada a recomputar.

### Eixo 3 — Limiar
Proposta: **primeiro** verificar coerência interna de cada agente (ABCD: soma vs. 4.75; Menzies: soma positivas−negativas vs. o limiar que o próprio texto cita, se citar; SPCL: contagem "sim" vs. limiar 3 — mesmo padrão já visto nos achados da revisão qualitativa, ex. HAM_0000340). **Não** comparar automaticamente a decisão do sumarizador ao veredito do ABCD como "descumprimento" — registrar como concordância/divergência (isso é o Eixo 4). Onde a regra real de cada método (ex. limiar exato do Menzies, que não está tão explicitado no schema quanto o do ABCD) não está clara no código/prompt, isso deve ficar registrado como "regra não confirmada", não assumida.

### Eixo 4 — Concordância
Tabela proposta (sem votação majoritária como regra, sem equiparar divergência a erro):

| | Unânime melanoma | Unânime não-melanoma | Divergente | Parecer ausente/inválido em ≥1 método |
|---|---|---|---|---|
| Sumarizador concordante | — | — | — | — |
| Sumarizador divergente | — | — | — | — |
| Sumarizador indeterminado | — | — | — | — |

Preenchimento depende de extrair um veredito categórico de ABCD/Menzies/SPCL (mesmo parsing do Eixo 2/3) — hoje eles não têm campo de decisão, só prosa. "Parecer ausente ou inválido" usa `call_status`/extração falha, categoria própria, nunca colapsada em "divergente".

### Eixo 5 — Incerteza
Categorias realmente registradas: só `melanoma`/`nao_melanoma`/`indeterminado` (contrato) ou o vocabulário de 5 estados de `case_status` quando o contrato está ausente — **nenhuma probabilidade**. Proposta honesta: **não** é possível reproduzir "calibração probabilística" no sentido de uma curva de calibração (exige score contínuo). O que é possível e descritivo: frequência observada de `binary_target` real por categoria declarada (ex.: "das lesões em que o sumarizador declarou `melanoma`, X% têm `dx` real de melanoma; das `indeterminado`, Y%") — e mesmo isso **sem tratar "indeterminado" como ponto intermediário de risco por definição**, só como uma categoria própria a ser cruzada. Se o pesquisador quiser uma noção ordinal de suspeição, teria que vir de uma leitura textual adicional (ex. severidade declarada no SPCL/Menzies) — isso seria uma nova análise qualitativa, não uma calibração quantitativa, e precisa ser pedida explicitamente.

---

## 4. Regras ainda dependentes de decisão do pesquisador

1. **Tolerância de arredondamento** para "escore recomputável" vs. "inconsistência aritmética" no Eixo 2 (ex.: diferença ≤0,05 ainda conta como consistente, por causa de arredondamento intermediário do próprio modelo?) — não decidido, não vou escolher um valor sem aprovação.
2. **Escopo**: só as 300 lesões (paridade entre os 4 modelos) ou também a escala cheia (2.994) para Gemini/GPT, reportada separadamente? (§2, "Sobre cobertura maior")
3. **Limiar real do Menzies** para uso no Eixo 3 — não encontrei uma constante explícita equivalente ao `4,75` do ABCD; os textos observados mencionam resultado qualitativo ("perfil benigno") mais do que uma comparação numérica contra um limiar fixo. Precisa confirmação de onde essa regra está definida (prompt? conhecimento do próprio modelo?) antes de qualquer verificação de limiar para esse método.
4. **Granularidade do crosstab do Eixo 5**: por `dx` (subtipo) ou só por `binary_target`? Por modelo separadamente ou agregado?
5. **O que fazer com os registros já sinalizados `nao_avaliavel`/sem contrato de decisão** (ex. GPT/Gemini em condições sem `decisao_final`, ou papéis com `call_status≠ok`) — excluir do denominador (como a revisão qualitativa já faz) é a convenção natural, mas não assumo isso sem confirmação.

---

## 5. Proposta mínima de implementação (para aprovação, não implementada)

Um único script read-only, `scripts/survey_five_axes_complement.py` (nome provisório), que:
1. Reusa `src.evaluation.stage6_sources` (carregamento + seleção oficial) e `src.evaluation.response_template_extraction` — **zero chamada nova a modelo/API**.
2. Para os 300×4 (ou 2.994×2 + 300×2, se aprovado — item 2 da seção 4), extrai via regex os componentes numéricos de ABCD/Menzies/SPCL e classifica cada registro nas 6 categorias do Eixo 2.
3. Gera a tabela de concordância do Eixo 4 (categórico, sem votação).
4. Gera o crosstab descritivo do Eixo 5 (categoria declarada × `dx`/`binary_target` real).
5. Produz **só CSVs/relatório** — nenhuma alteração em `review_template.csv`, logs, decisões oficiais, classificadores, prompts, manifestos, ou nas 6 análises quantitativas/Grad-CAM.
6. Qualquer achado do Eixo 1 (campo ausente/fora de domínio) é reportado por registro, não resumido numa taxa única, para não duplicar `stage6_operational_status`.

Este script seria entregue para o pesquisador rodar (`feedback_no_autonomous_execution`), com saída determinística e rastreável (mesma chave `model/role/condition/lesion_id/image_id/attempt_timestamp_utc` dos call logs).

**Isto é uma análise adicional definida agora, após este levantamento — não estava pré-especificada em nenhum documento anterior.** Só deve ser implementada após sua aprovação explícita, e após as decisões da seção 4.

---

## 6. Exemplos reais (não selecionados por serem problemáticos — só os primeiros casos encontrados por ordem de leitura)

**ABCD recomputável, consistente** — Gemini, HAM_0000005, S2:
```
assimetria='1: ...' bordas='4: ...' cor='3: ...' estruturas='2: ...'
explicacao='Cálculo da soma ponderada: (1*1.3)+(4*0.1)+(3*0.5)+(2*0.5)
= 1.3+0.4+1.5+1.0 = 4.2. Como o resultado final (4.2) é inferior a 4.75,
a lesão é classificada segundo o critério ABCD como benigna.'
```
Recomputado: 1,3+0,4+1,5+1,0 = 4,2 — bate com o declarado. Caso "consistente", não "problemático".

**CORREÇÃO (apontada pelo pesquisador, 2026-11-26)** — GPT, HAM_0000005, S2: `decision_status=ok`, `decisao_final=indeterminado`. Isto é um **contrato válido e completo**, não um caso "sem contrato resolvido por heurística lexical" como a versão anterior deste documento afirmou por engano. `classified_status=nao_reconhecido` é só o resultado do classificador lexical v1/v2 (heurística de palavra-chave, não o contrato), que diverge do contrato neste registro — mas essa divergência **não invalida nem contamina** o contrato oficial, que já está `ok`. Decisão confirmada para a implementação: usar exclusivamente `decisao_final` quando `decision_status==ok`; `classified_status`/`classified_status_v2` nunca são usados como fallback (ver `docs/reconstruction/37_five_axes_complement_implementation.md`).

**Fonte oficial com reprocessamento necessário** — Gemini, papel `summary`: o `call_log_main.jsonl` base tem `raw_response_text` serializado como lista de blocos (`[{'type': 'text', 'text': '...'}]`), o que por si só já impede extração direta de `decisao_final` sem passar pelo reprocessamento oficial (`decisao_final_reprocessing_report.json` registra 11.992 registros recuperados dessa forma, zero perdidos). Isso ilustra por que a fonte oficial não é uniforme entre modelos (§2).

---

## 7. O que esta entrega não fez

Não recomputei nenhum escore, não montei nenhuma tabela de concordância real, não escrevi nenhum script. Não toquei `review_template.csv`, nenhum call log, nenhum manifesto, nenhuma decisão oficial, as seis análises quantitativas ou o Grad-CAM. Não executei nenhum comando. Aguardo decisão do pesquisador sobre a seção 4 e aprovação da proposta da seção 5 antes de implementar qualquer coisa.
