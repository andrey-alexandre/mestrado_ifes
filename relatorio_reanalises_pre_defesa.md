# Relatório das reanálises pré-defesa — implementação

Data: 2026-12-21. Atualizado: 2026-12-29 (enquadramento vinculante de
triagem, seção 0). Branch: `feature/inspection`. Autor: sessão de
Claude Code responsável pela frente experimental (chat B do
`Plano_Execucao_Revisao_Pre_Defesa.md`).

**Aviso de execução — leia antes de tudo.** Esta sessão opera, por
padrão, sob um modo de trabalho vigente no projeto: nenhum código é
executado por iniciativa própria. Em 2026-12-29, mediante autorização
explícita do pesquisador nesta conversa (exceção pontual, não revoga a
regra padrão para sessões futuras), os três scripts abaixo FORAM
executados localmente (`.venv` do repositório), sem nenhuma chamada de
API/Ollama — só leitura e processamento de `sample_manifest.csv`,
`s0_cnn_scores.csv` e os `call_log_main.jsonl` já existentes. Os
números das seções 2.2 e "Resultados reais" abaixo são REAIS. Os
comandos exatos estão na seção 6.

## 0. Atualização vinculante (2026-12-29) — a triagem substitui a avaliação diagnóstica

**Esta seção prevalece sobre qualquer passagem conflitante do resto do
documento.** Em 2026-12-29 o planejamento determinou que a TRIAGEM
passa a ser a comparação principal, substituindo a avaliação
diagnóstica binária (positivo/negativo) usada na entrega de 2026-12-21.
Não há mais uma avaliação diagnóstica paralela tratada como principal.

**Mapeamento de triagem (único, vinculante)**: melanoma (positivo) →
encaminhar; indeterminado explícito → encaminhar; não melanoma
(negativo) → não encaminhar. Recusa, resposta inválida, falha técnica,
ausência de execução e máscara vazia permanecem SEM decisão
operacional — nunca viram encaminhamento nem não encaminhamento. As
células da matriz de confusão agora descrevem TRIAGEM, não confirmação
diagnóstica: VP = melanoma encaminhado; FN = melanoma não encaminhado;
FP = não melanoma encaminhado; VN = não melanoma não encaminhado.

**Cobertura-alvo da seleção da CNN**: passa a ser a cobertura
OPERACIONAL do VLM (positivo+negativo+indeterminado), não mais só a
cobertura binária diagnóstica (positivo+negativo). Se a cobertura
operacional do VLM for 100%, a CNN usa todas as suas ocorrências
elegíveis — nenhuma abstenção artificial é criada. O limiar/checkpoint
da CNN continuam os originais; a saída positiva da CNN já É a decisão
de encaminhar (a CNN nunca produz "indeterminado"), então o lado da CNN
não precisou de nenhuma lógica nova — só o valor de k mudou de
significado.

### 0.1 Controle de mudanças — o que foi efetivamente recalculado

Esta não foi uma troca de títulos de tabela. A lógica de seleção da
CNN e de extração de decisões do VLM foi reescrita em
`src/evaluation/reanalise_pre_defesa/contrasts.py`:

- `vlm_decisions_in_ids` (antiga, só positivo/negativo) foi
  **substituída** por `vlm_triage_decisions_in_ids` (positivo E
  indeterminado → "encaminhar"; negativo → "não encaminhar") como a
  função que alimenta `compute_point_estimate`/`run_bootstrap_contrast`
  — ou seja, o próprio contraste principal CNN-vs-VLM. A antiga função
  foi preservada só como `vlm_diagnostic_binary_decisions_in_ids_secondary`,
  explicitamente marcada como secundária/legada, **não usada em
  nenhum contraste principal**.
- `extract_binary_f1` (função diagnóstica separada usada pelo motor
  genérico de H2/H3) foi **removida** de `contrasts.py`; H2/H3 agora
  usam `triage.extract_triage_f1` (mesma função já usada pela triagem
  desde a entrega anterior) — unificando o critério.
- O script principal (`scripts/run_reanalise_pre_defesa_main.py`) teve
  as seções 4-7 reordenadas e reescritas: a construção do status
  original da CNN e dos `triage_configs` foi antecipada (antes só
  existia na seção de triagem, agora alimenta também a tabela de
  estados operacionais e o primeiro passo); H2/H3 passou de
  `compute_point_estimate` (que embutia, sem necessidade, uma seleção
  de CNN irrelevante para esse contraste) para
  `triage.compute_triage_indicators` direto.
- Nenhum artefato histórico foi tocado; as saídas continuam em
  `experiments/evaluation/reanalise_pre_defesa_2026_12/` (mesmo
  diretório — os arquivos CSV/JSON serão sobrescritos com os novos
  nomes de coluna/semântica na próxima execução, não há execução
  anterior real para preservar).

### 0.2 Tabelas e conclusões substituídas (nota para o chat D)

**Nenhuma delas continha números reais ainda** (nada foi executado até
agora) — mas se você (chat D) ou qualquer leitura anterior tiver
assumido a formulação de 2026-12-21 como a comparação principal,
substitua pelo seguinte:

| Tabela/conceito anterior (2026-12-21) | Situação agora |
|---|---|
| `tabela_contraste_principal.csv` com `k_cobertura_binaria_vlm` e células diagnósticas positivo/negativo | **Substituída.** Mesma tabela, agora `k_cobertura_operacional_vlm` e células de triagem explícitas (`vp_melanoma_encaminhado_*` etc.). |
| `tabela_h2_h3_descritiva.csv` com F1 diagnóstico (via `compute_point_estimate`/binário) | **Substituída.** Mesmo arquivo, agora F1 de triagem (`f1_triagem_a`/`f1_triagem_b`), cobertura operacional em vez de binária. |
| Qualquer alegação de "comparação diagnóstica principal" e "triagem como análise complementar" | **Invertida.** A triagem é agora a única comparação principal; não há mais uma visão diagnóstica paralela tratada como tal. |
| `tabela_triagem.csv`/`tabela_triagem_diferencas.csv` | Mantidas, sem mudança de definição — já eram triagem desde 2026-12-21; agora deixam de ser "complementares" e passam a ser consistentes com a comparação principal. |
| `tabela_estados_operacionais.csv` | Estendida (nova linha `cnn_s0_original`), não substituída. |
| ROC/AUC (`roc_auc.json`) | **Sem mudança de lógica** — já usava pontos de triagem do VLM desde a entrega anterior; só a linguagem/comentários foram reforçados. |
| Nova: `tabela_triagem_cobertura_por_sistema_PRIMEIRO_PASSO.csv` | **Tabela nova**, exigida como primeiro passo antes de qualquer contraste (contagens dos 8 estados + encaminhamentos/não-encaminhamentos + cobertura operacional, por sistema/condição). |

**Nenhuma conclusão científica foi gerada em nenhuma das duas versões**
(nada executado) — portanto não há conclusão de texto a retratar, só a
estrutura/definição das tabelas que o chat D deve usar quando os
números reais chegarem.

## 0.3 Resultados reais (executado em 2026-12-29)

Números retirados diretamente dos CSV/JSON gerados — ver seção 6 para
reexecutar. Interpretação preliminar, não decisão final para o texto.

**Contraste principal (triagem, cobertura operacional equivalente)**:

| Par | F1 VLM | IC95% VLM | F1 CNN seletiva | IC95% CNN | Diferença (VLM−CNN) | Limite unilateral 95% | Superioridade do VLM sustentada? |
|---|---|---|---|---|---|---|---|
| Gemini multi-S2 vs. CNN (k=2.994) | 0,241 | [0,223; 0,258] | 0,389 | [0,346; 0,432] | −0,148 | −0,183 | **Não** |
| GPT multi-S2 vs. CNN (k=2.955) | 0,175 | [0,169; 0,181] | 0,395 | [0,351; 0,437] | −0,220 | −0,255 | **Não** |

Em ambos os pares a CNN seletiva (mesma cobertura operacional, mesma
regra de confiança) supera o F1 de triagem do VLM multiagente S2 — o
limite inferior unilateral é bem negativo, não há evidência de
superioridade do VLM neste contraste. Composição: Gemini encaminha
1.273/2.994 (42,5%) elegíveis, sensibilidade 0,741/especificidade
0,603; GPT encaminha 2.394/2.955 (81,0%), sensibilidade
0,951/especificidade 0,202 — o GPT encaminha quase tudo, o que explica
sua precisão baixa (0,096) apesar da sensibilidade alta.

**H2 (multiagente vs. direto, mesmo modelo)**: Gemini multiagente-S0
supera o direto-S0 em F1 de triagem (+0,089, IC [0,076; 0,102],
positivo) — evidência de melhora com a configuração multiagente para
o Gemini. GPT também positivo, porém menor (+0,014, IC [0,003; 0,024]).

**H3 (contorno S1/S2 vs. S0)**: para ambos os modelos, S1 e S2 têm F1
de triagem LIGEIRAMENTE MENOR que S0 (Gemini: −0,010 e −0,013; GPT:
−0,016 e −0,013), a maioria dos IC excluindo zero no lado negativo
(GPT) ou incluindo zero (Gemini S1) — sem evidência de que o contorno
vermelho melhore a triagem; se algo, leve piora na maioria dos
contrastes.

**ROC/AUC da CNN**: AUC global = 0,794 (3.000/3.000 elegíveis). No
domínio operacional compatível com cada VLM, a CNN tem sensibilidade
retrospectiva MAIOR à mesma especificidade aproximada: Gemini (FPR≈0,40)
— CNN 0,806 vs. VLM 0,741; GPT (FPR≈0,80) — CNN 0,971 vs. VLM 0,951.
Consistente com a CNN superando o VLM também na comparação principal.

**Disponibilidade de cor nos pareceres ABCD (C15)**: campo "cor" extraído
com sucesso em 99,0%–100% dos pareceres, em TODAS as condições
incluindo S0 (Gemini S0: 100%; GPT S0: 99,3%) — confirma que o modelo
relata informação de cor mesmo quando não há contorno real na imagem
(S0), consistente com a limitação já documentada (instrução idêntica
nas três condições).

**C25**: amostra sorteada com sucesso — assentos de Hamilton por `dx`
não-melanoma: akiec=2, bcc=2, bkl=5, df=1, nv=39, vasc=1 (soma=50,
conferido). Nenhuma chamada de API foi feita.

## 0.5 Tentativa real de execução do C25 (2026-12-29) — bloqueio de dados, zero custo

Mediante autorização explícita, tentei executar a primeira das três
rodadas do C25 nesta máquina (Windows). Dois achados concretos:

1. **O executor oficial (`run_full_scale_vlm_matrix.py --scope
   local_s2_subset`) está hard-codado para exigir exatamente 300
   lesões** — não aceita o manifesto de 100 lesões do C25. Escrevi um
   script NOVO e separado, `scripts/run_c25_repeatability_execution.py`,
   que reusa as mesmas funções de baixo nível (prompts, temperatura,
   schema, formato de log) sem tocar no executor oficial — decisão
   confirmada com você antes de escrever código.
2. **As imagens S2 não existem nesta máquina.** `--mode plan` (sem
   custo) confirmou 100 lesões/400 chamadas planejadas corretamente; a
   tentativa de `--mode execute` falhou imediatamente — **antes de
   qualquer chamada real à API, zero custo incorrido** — porque
   `experiments/multiagent/s0_s1_s2_images/s2/` só existe no Mac
   (caminhos absolutos `/Users/andrey.basilio/...` no manifesto
   S0/S1/S2); aqui só há a pasta `examples/` com 5 imagens
   ilustrativas.

**Decisão combinada**: rodar `scripts/run_c25_repeatability_execution.py`
no Mac (já commitado nesta branch), não aqui. A credencial
`GOOGLE_API_KEY` usada nesta tentativa foi colada diretamente na
conversa (não via terminal) — **recomendo fortemente revogar/girar essa
chave no Google AI Studio/Cloud Console**, já que ficou exposta no
histórico desta sessão.

## 0.4 Entrega para o chat D (2026-12-29)

Produzida por `scripts/export_dissertation_tables_triagem.py` (exportação
pura, sem recalcular nada — lê os CSV/JSON já reais da seção 0.3), em
`experiments/evaluation/reanalise_pre_defesa_2026_12/`:

- **`mapa_substituicao_D.md`** — as 8 linhas pedidas (tabela/resultado
  anterior; arquivo novo; população/condição/denominadores; estimativas
  e IC com método; mudança de interpretação; indisponibilidades e
  motivo), incluindo a verificação explícita de que os indeterminados
  alteram o alvo de seleção da CNN (k binário→operacional: Gemini
  1.976→2.994; GPT 740→2.955).
- **`dissertation_tables_triagem/`** — `distribuicao_triagem_3000.tex`
  (substitui as linhas de cobertura binária de `distribuicao_3000.tex`),
  `tabela_contraste_principal_triagem.tex`, `tabela_h2_h3_triagem.tex`,
  `tabela_roc_triagem.tex`, cada um com um `.csv` irmão — estilo LaTeX
  (booktabs/longtable, vírgula decimal) igual ao já usado pelo projeto
  em `complemento_revisores/` e `final_quantitative_analysis_v2_wilson/
  dissertation_paired_tables/`, para D copiar/adaptar sem transcrever
  números.
- **`numeros_resumo_conclusao.json` / `.md`** — composição da amostra,
  cobertura operacional por sistema, desempenho de triagem com IC,
  diferenças de H2/H3, AUC, disponibilidade de cor e status de C25/C19,
  em formato estruturado (JSON) e prosa de apoio (Markdown) para
  resumo.tex/abstract.tex/conclusao.tex.

Resultados indisponíveis reportados ao chat D (não resolvidos
silenciosamente): análise descritiva da amostra de 300 sob triagem;
diferença de cobertura OPERACIONAL com IC bootstrap (equivalente à
antiga `tabela_cobertura_acertos.tex`); métricas de repetibilidade C25
(zero execuções feitas).

## 1. Inventário e reconciliação (Etapa 1)

Fonte oficial confirmada e usada por todo o código novo (nunca um
extrator histórico substituído):

| Artefato | Caminho | Observação |
|---|---|---|
| Manifesto principal | `experiments/sampling/sample_manifest.csv` | 3.000 lesões, hash registrado em `docs/reconstruction/10_frozen_sample_registry.md`, conferido. |
| Escores CNN | `experiments/cnn_baseline/s0_ham10000_eval/s0_cnn_scores.csv` | Probabilidade (não logit), limiar 0,0811 preservado. Checkpoint só por SHA-256 (binário não versionado por desenho). |
| Preparação S0/S1/S2 | `experiments/multiagent/s0_s1_s2_preparation_manifest.csv` | 6 máscaras S2 vazias confirmadas (IDs batem com o esperado). |
| Decisões oficiais Gemini | `.../gemini-3.1-flash-lite/call_log_main.jsonl` + reprocessamento `.../reprocessing/call_log_main.decisao_final_reprocessed.jsonl` | **Usar sempre o reprocessamento** — o log bruto do Gemini tem `raw_response_text` contaminado (repr Python de blocos), `decisao_final` não confiável sem o merge. |
| Decisões oficiais GPT | `.../gpt-5.4-nano/call_log_main.jsonl` | Sem reprocessamento necessário. **Bandeira amarela herdada**: `docs/reconstruction/31_*` registra a matriz GPT de 3.000 como possivelmente incompleta (`provisorio=True` em versões anteriores) — confirme o `is_provisional` atual antes de tratar os números do GPT como finais. |
| Classificação operacional (8 estados) | `src.evaluation.stage6_operational_status` | Reusado sem modificação. |
| Seleção de tentativa oficial | `src.evaluation.stage6_sources.select_official_call_records` | Reusado sem modificação (mais recente por timestamp, cego ao resultado). |

**Extratores a NUNCA usar para esta reanálise** (legados/piloto,
confirmados via grep de imports): `src.evaluation.case_status`,
`src.evaluation.case_status_v2`. A cadeia oficial é
`stage6_sources` → `stage6_operational_status` →
`explicit_decision_contract`.

**Achado de inventário não solicitado, mas relevante**: o diretório de
saída da v1 (`final_quantitative_analysis`, sem Wilson) não existe mais
no working tree — só a v2 (`final_quantitative_analysis_v2_wilson`).
Não impede esta reanálise (que não depende da v1), mas impede comparar
v1×v2 diretamente a partir do disco.

## 2. Reanálises estatísticas (Etapa 2) — C05, C12, C16, C18

Código novo em `src/evaluation/reanalise_pre_defesa/` (9 módulos) +
`scripts/run_reanalise_pre_defesa_main.py`. Nenhum artefato histórico é
modificado; saída em diretório novo
`experiments/evaluation/reanalise_pre_defesa_2026_12/`.

### 2.1 O que foi implementado, módulo a módulo

- `cnn_confidence.py` — confiança = distância logit absoluta ao limiar
  (protocolo §6.1), float64, clipping só para a ordenação. Permutação
  de desempate fixa: NumPy PCG64, semente 20261106, sobre os IDs
  ordenados do manifesto completo.
- `selection.py` — seleção top-k exata (nunca arredondada), tanto na
  amostra observada (`select_top_k_observed`, devolve inviabilidade
  explícita se k > elegíveis) quanto por ocorrência dentro de uma
  réplica bootstrap (`select_top_k_occurrences_in_replica`, desempate
  final pela posição da ocorrência na réplica).
- `metrics.py` — **F1 primário com a fórmula direta** `2TP/(2TP+FP+FN)`
  (indefinido só se esse denominador for zero) — deliberadamente
  DIFERENTE do F1 de `src.evaluation.stage6_metrics` (que exige
  precisão E sensibilidade definidas), conforme protocolo §7 pede
  explicitamente. BA, acurácia, cobertura por classe, acertos sobre o
  total — todos com `None` (nunca 0,0) em denominador zero.
- `bootstrap_numpy.py` — gerador **NumPy PCG64, semente 42, 5.000
  réplicas**, estratificado por `dx`. Deliberadamente um gerador NOVO,
  distinto de `src.evaluation.stage6_bootstrap` (que usa `random.Random`
  da stdlib e alimenta a metodologia Wilson/v2, não comparável
  bit-a-bit). Percentis bilaterais (2,5/97,5) e limite unilateral
  (percentil 5), `numpy.percentile(method="linear")`.
- `contrasts.py` — motor dos contrastes. **Atualizado em 2026-12-29**:
  `vlm_triage_decisions_in_ids` (positivo+indeterminado → encaminhar;
  negativo → não encaminhar) é agora a função que define o contraste
  principal CNN-vs-VLM (`compute_point_estimate`/`run_bootstrap_contrast`,
  k = cobertura OPERACIONAL, não mais só binária). A antiga versão
  diagnóstica (só positivo/negativo) foi preservada como
  `vlm_diagnostic_binary_decisions_in_ids_secondary`, explicitamente
  não usada em nenhum contraste principal. O motor GENÉRICO
  (`run_bootstrap_single_config`/`run_bootstrap_paired_difference`) é
  reusado por H2/H3 e pela triagem, ambos agora com o mesmo extrator
  `triage.extract_triage_f1` — ver seção 0.
- `triage.py` — fonte única da regra de triagem (`triage_decision`,
  `ENCAMINHAR`/`NAO_ENCAMINHAR`/`SEM_DECISAO_OPERACIONAL`), importada
  por `contrasts.py` (nunca duplicada). Indeterminado explícito =
  encaminhar; negativo = não encaminhar; recusa/inválida/falha/
  ausência/máscara vazia seguem sem decisão operacional. CNN usa a
  decisão ORIGINAL (nunca a seletiva) nesta visão por sistema. Domínio
  operacional comum só para compatibilizar denominadores entre dois
  sistemas, nunca a interseção binária.
- `roc.py` — ROC/AUC da CNN por varredura de limiares reais (sem
  scikit-learn, sem `np.trapz`/`np.trapezoid` por causa de instabilidade
  de nome entre versões do NumPy — soma de trapézios manual). Ponto do
  VLM = (1-especificidade, sensibilidade) nunca uma curva inventada.
  Busca retrospectiva: maior sensibilidade com FPR ≤ FPR do VLM,
  desempate por menor FPR e depois maior limiar.
- `c25_sampling.py` — ver seção 4.
- `loading.py` — fina camada sobre `stage6_sources`, mesmos caminhos
  usados por `run_final_quantitative_analysis_v2_wilson.py`.

### 2.2 O que `run_reanalise_pre_defesa_main.py` produz (ao ser executado)

1. `base_longa_por_lesao.csv` — 3.000 linhas, estado operacional de
   cada uma das 8 configurações (Gemini/GPT × direto-S0/multi-S0/S1/S2)
   + escore/confiança/posição de desempate da CNN.
2. `tabela_estados_operacionais.csv` — os 8 estados, total e por classe,
   por configuração **+ linha `cnn_s0_original`**, com `assert` de que a
   soma bate com N.
3. **`tabela_triagem_cobertura_por_sistema_PRIMEIRO_PASSO.csv`** (nova,
   gerada ANTES de qualquer contraste) — total do manifesto, contagens
   das 3 respostas originais (positivo/negativo/indeterminado), das 5
   demais categorias sem decisão operacional, encaminhamentos, não
   encaminhamentos, e cobertura operacional total/por classe, por
   sistema e condição (ver seção 0).
4. `tabela_contraste_principal.csv` — Gemini-multi-S2 vs. CNN seletiva e
   GPT-multi-S2 vs. CNN seletiva **em cobertura OPERACIONAL** (não mais
   binária): células VP/FN/FP/VN de triagem explícitas para VLM e CNN,
   F1/sensibilidade/especificidade/precisão/acurácia/BA de triagem,
   IC95% bilateral (VLM, CNN e diferença), limite inferior unilateral
   de 95% da diferença, e `superioridade_sustentada_vlm` (só True se o
   limite unilateral for estritamente >0 — nunca interpretado como
   não-inferioridade).
5. `tabela_h2_h3_descritiva.csv` — multiagente-vs-direto (H2) e
   S1-vs-S0/S2-vs-S0 (H3), por modelo, agora em F1 de triagem, com
   IC95% bilateral e limite unilateral da diferença, cobertura
   operacional (não mais binária), sem CNN, sem interseção.
6. `tabela_triagem.csv` e `tabela_triagem_diferencas.csv` — métricas de
   triagem (F1/sensibilidade/especificidade/BA com IC95% bootstrap) por
   sistema/condição e diferenças pareadas no domínio operacional comum
   — complementam, sem repetir, o primeiro passo (item 3).
7. `roc_auc.json` + `roc_curva_global_cnn.csv` — AUC global da CNN,
   ponto de TRIAGEM do VLM e comparação retrospectiva no domínio
   operacional compatível, para Gemini e GPT multiagente S2 (lógica sem
   mudança desde 2026-12-21 — já usava triagem).
8. `config_protocolo.json` — sementes, versão do NumPy, caminhos de
   entrada, mapeamento de triagem explícito,
   `"enquadramento_vinculante_triagem_2026_12_29": true`,
   `"NAO_EXECUTADO_PELO_ASSISTENTE": true`.

### 2.3 Limitação explícita desta entrega

A análise descritiva complementar da amostra de 300 lesões (linha final
da tabela de contrastes do protocolo, §4.2) **não foi implementada**
nesta rodada por restrição de tempo — ficou de fora para não entregar
código de reamostragem separado sem revisão cuidadosa. É uma extensão
mecânica do mesmo `bootstrap_numpy`/`contrasts` sobre
`MANIFEST_300`/`local_300_s2_subset_matrix`, não um novo desenho
metodológico. Reportado aqui como pendência explícita, não como "já
coberto".

## 3. Protocolos, prompts e Tabela 26 (Etapa 3) — C14, C15

### 3.1 Referencial da Tabela 26 — achado principal

**O código que gerou a Tabela 26 original da dissertação não existe
neste repositório.** O módulo mais próximo,
`src/evaluation/five_axes_complement.py` (+ `scripts/run_five_axes_
complement_survey.py`), é explícito no próprio docstring: "esta é uma
ADAPTAÇÃO desses eixos ao protocolo final... definida DEPOIS da coleta,
não uma reconstrução do código original da qualificação (que não existe
neste repositório)" — e está escopado às **300 lesões complementares**
(Gemini/GPT/Qwen3-VL/MedGemma, S2), não às 3.000 da matriz principal.

Quando esse extrator FOI auditado dirigidamente (`docs/reconstruction/
37_*` e `38_*`, 20+ casos reais conferidos por leitura de texto bruto),
confirmou-se que o **referencial que ele aplica é o PROMPT** (pesos e
limiares literais de `src/agents/agents.py`), nunca o protocolo clínico
publicado — ou seja, mede exclusivamente a segunda das três perguntas
do dossiê bibliográfico (§5.5): "o modelo seguiu a instrução que
recebeu?" (aderência operacional), nunca a primeira ("o prompt
representa o protocolo publicado?", já respondida pelo dossiê
bibliográfico, tabela §5.4) nem a terceira ("o critério visual está
correto?", correção clínica — **não demonstrada por nenhum dos dois**).

**Conclusão para a dissertação**: ao descrever a Tabela 26, declarar
explicitamente que ela mede aderência à instrução recebida (não ao
protocolo original, nem correção clínica), e que o extrator que a
produziu nesta forma é uma reconstrução posterior, não o código
original usado à época — sem apresentar isso como uma lacuna do texto
(o próprio Apêndice A já é cauteloso quanto a isso) nem como um erro do
pesquisador.

### 3.2 Disponibilidade de informações de cor nos pareceres (C15)

Script novo `scripts/run_cor_disponibilidade_pareceres.py`, reusando
sem modificação `five_axes_complement.analyze_abcd_record` (o extrator
já auditado) sobre o campo "cor" do ABCD, nas 3.000 lesões, Gemini e
GPT, S0/S1/S2 (role `diagnostic_abcd`) — escala que a auditoria original
de 2026-11-26/27 não cobriu (ficou em 300). Ao ser executado, produz
`cor_disponibilidade_pareceres.csv` com taxa de extração bem-sucedida do
campo cor por modelo/condição e a distribuição de valores — responde
diretamente "o modelo relata informação de cor nos seus pareceres,
mesmo em S0 (sem contorno real)?", sem inferir correção clínica a
partir disso. Não executado nesta entrega.

## 4. Repetibilidade C25 (Etapa 4) — preparação, sem API

- `src/evaluation/reanalise_pre_defesa/c25_sampling.py` — método de
  Hamilton (maiores restos, desempate lexicográfico) para distribuir 50
  vagas de não-melanoma pelos 6 `dx` elegíveis (S2 disponível); 50
  melanomas por amostra aleatória simples sem reposição. NumPy PCG64,
  semente 20261118.
- `scripts/run_reanalise_pre_defesa_c25_prep.py` — ao ser executado,
  escreve o manifesto de 100 lesões, o universo elegível completo com
  probabilidades de inclusão (para ponderação por estrato futura), e um
  orçamento aproximado.
- `experiments/evaluation/reanalise_pre_defesa_2026_12/c25_repetibilidade/
  PLANO_EXECUCAO_C25.md` — comandos exatos reusando o executor JÁ
  existente (`scripts/run_full_scale_vlm_matrix.py --scope
  local_s2_subset`, que já restringe a execução a só multiagente S2),
  3 vezes, cada uma em `--output-dir` novo.

**Bloqueio real encontrado (não resolvido, reportado ao planejamento)**:
`CallRecord` (`src/multiagent/vlm_direct.py`) **não loga token, custo
ou preço em nenhuma chamada histórica** — só `elapsed_s` e o texto bruto.
O orçamento preparado usa latência e contagem de CARACTERES como
proxies aproximados, explicitamente rotulados como tal; tarifas
vigentes, política de retentativa e disponibilidade atual do
identificador `gemini-3.1-flash-lite` precisam ser confirmadas pelo
pesquisador antes de qualquer chamada — não presumidas a partir do
histórico.

## 5. Lista de bloqueios e ambiguidades reportados (não resolvidos silenciosamente)

1. GPT 3.000-lesões pode estar `provisorio` — confirmar antes de tratar
   como final (herdado da v2, não desta reanálise).
2. Diretório de saída da v1 (`final_quantitative_analysis`) ausente do
   working tree — impede comparação v1×v2 direta do disco.
3. Código original da Tabela 26 não existe no repositório; referencial
   recuperável (five_axes_complement) é pós-hoc, 300 lesões, e mede
   aderência à instrução, não ao protocolo nem à correção clínica.
4. Sem token/custo logado para nenhuma chamada histórica — orçamento
   C25 é aproximado por latência/caracteres, não por token real.
5. Identificador de modelo `gemini-3.1-flash-lite` precisa ser
   reconfirmado como resolvendo para a mesma revisão antes da execução
   de C25 (revisões de API não são imutáveis, já registrado no texto).
6. Análise descritiva complementar da amostra de 300 (protocolo §4.2,
   última linha) não implementada nesta rodada — extensão pendente.

## 6. Como executar (já executado em 2026-12-29; comandos para reexecução)

```
cd C:\Projetos\IFES\mestrado_ifes
./.venv/Scripts/python.exe scripts/run_reanalise_pre_defesa_main.py
./.venv/Scripts/python.exe scripts/run_cor_disponibilidade_pareceres.py
./.venv/Scripts/python.exe scripts/run_reanalise_pre_defesa_c25_prep.py
```

Nota: o `python`/`python3` do PATH neste Windows são stubs da
Microsoft Store (não funcionam); `py -3` funciona mas não tem
`scipy` instalado. Use sempre o interpretador do `.venv` do
repositório (`numpy` 2.5.3, `scipy` 1.18.1 confirmados lá).

Dependências: `numpy`, `scipy` (já em `requirements.txt`, nenhuma nova).
Nenhum dos três disparou chamada de API/Ollama. Saída real em
`experiments/evaluation/reanalise_pre_defesa_2026_12/` (incluindo
`c25_repetibilidade/`), já commitada em `feature/inspection`.

## 7. Mapa C01–C25 atendido por esta entrega

| Comentário | Situação após esta entrega |
|---|---|
| C05 (hipóteses/métrica primária/multiplicidade) | Implementado (F1 primário, sem Bonferroni, H1/H2/H3 operacionalizadas) — **resultados pendentes de execução**. |
| C12 (ROC/AUC/pontos operacionais) | Implementado (`roc.py`) — resultados pendentes de execução. |
| C14 (protocolo publicado vs. prompt) | Já coberto pelo dossiê bibliográfico (§5.4); Tabela 26 esclarecida na seção 3.1 acima. Não resolvido por reexecução — é achado documental. |
| C15 (contorno vermelho/cor) | Fidelidade do contorno já confirmada pela auditoria anterior; disponibilidade de cor nos pareceres tem script pronto (seção 3.2) — resultado pendente de execução. |
| C16 (triagem com indeterminado) | Implementado (`triage.py`) — desde 2026-12-29 a triagem É a comparação principal (não mais complementar), ver seção 0. Resultados pendentes de execução. |
| C18 (comparação principal sob abstenção) | Implementado — seleção da CNN em cobertura OPERACIONAL equivalente (`contrasts.py`, atualizado 2026-12-29). Resultados pendentes de execução. |
| C19 (avaliação humana/LLM julgador) | **Em espera, não tocado**, conforme instrução. |
| C22/C23 (discussão/conclusão) | Fora do escopo desta frente (chat D). |
| C25 (repetibilidade) | Preparação completa (amostra, manifesto, comandos, orçamento aproximado) — **nenhuma chamada feita**; execução aguarda autorização explícita. |

Demais comentários (C01–C04, C06–C11, C13, C17, C20, C21, C24) não são
de responsabilidade desta frente experimental (ver
`Plano_Execucao_Revisao_Pre_Defesa.md`, atribuições dos chats C/D).
