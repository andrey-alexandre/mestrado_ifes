# Relatório das reanálises pré-defesa — implementação

Data: 2026-12-21. Branch: `feature/inspection`. Autor: sessão de Claude
Code responsável pela frente experimental (chat B do
`Plano_Execucao_Revisao_Pre_Defesa.md`).

**Aviso de execução — leia antes de tudo.** Esta sessão opera sob um modo
de trabalho vigente no projeto: nenhum código é executado por iniciativa
própria (nem para "só conferir"/smoke test). Todo o conteúdo abaixo
descreve CÓDIGO ESCRITO E REVISADO, NÃO EXECUTADO. Nenhum número,
tabela ou figura deste relatório é um resultado real — são todos
espaços reservados/estruturas de saída que os scripts preencherão
quando você os rodar. Os comandos exatos estão na seção 6.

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
- `contrasts.py` — motor dos contrastes: estimativa pontual + bootstrap
  para (a) VLM-S2 vs. CNN seletiva (contraste principal, com seleção
  top-k recalculada em cada réplica) e (b) um motor GENÉRICO
  (`run_bootstrap_single_config`/`run_bootstrap_paired_difference`,
  parametrizado por um extrator de métrica) reusado tanto para H2/H3
  (sem CNN, cada configuração em suas próprias ocorrências, sem
  interseção) quanto para a triagem (seção seguinte).
- `triage.py` — indeterminado explícito = encaminhar; negativo = não
  encaminhar; recusa/inválida/falha/ausência/máscara vazia seguem sem
  decisão operacional. CNN usa a decisão ORIGINAL (nunca a seletiva) na
  triagem. Domínio operacional comum só para compatibilizar
  denominadores entre dois sistemas, nunca a interseção binária.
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
   por configuração, com `assert` de que a soma bate com N (o script
   falha ruidosamente se não bater, em vez de publicar um número errado).
3. `tabela_contraste_principal.csv` — Gemini-multi-S2 vs. CNN seletiva e
   GPT-multi-S2 vs. CNN seletiva: F1/sensibilidade/especificidade/BA
   pontuais, IC95% bilateral de F1 (VLM, CNN e diferença), limite
   inferior unilateral de 95% da diferença, e um booleano explícito
   `superioridade_sustentada_vlm` (só True se o limite unilateral for
   estritamente >0 — nunca interpretado como não-inferioridade).
4. `tabela_h2_h3_descritiva.csv` — multiagente-vs-direto (H2) e
   S1-vs-S0/S2-vs-S0 (H3), por modelo, com IC95% bilateral e limite
   unilateral da diferença F1, sem CNN, sem interseção.
5. `tabela_triagem.csv` e `tabela_triagem_diferencas.csv` — cobertura
   operacional, encaminhamentos/N, melanomas encaminhados/N1, F1/BA de
   triagem, com IC95% bootstrap nas MESMAS réplicas.
6. `roc_auc.json` + `roc_curva_global_cnn.csv` — AUC global da CNN,
   ponto do VLM e comparação retrospectiva no domínio operacional
   compatível, para Gemini e GPT multiagente S2.
7. `config_protocolo.json` — sementes, versão do NumPy, caminhos de
   entrada, `"NAO_EXECUTADO_PELO_ASSISTENTE": true`.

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

## 6. Como executar (você, não o assistente)

```
cd C:\Projetos\IFES\mestrado_ifes
python scripts/run_reanalise_pre_defesa_main.py
python scripts/run_cor_disponibilidade_pareceres.py
python scripts/run_reanalise_pre_defesa_c25_prep.py
```

Dependências: `numpy`, `scipy` (já em `requirements.txt`, nenhuma nova).
Nenhum dos três dispara chamada de API/Ollama. Devolva o conteúdo de
`experiments/evaluation/reanalise_pre_defesa_2026_12/` (incluindo
`c25_repetibilidade/`) para eu revisar os números reais antes de
qualquer integração ao texto da dissertação.

## 7. Mapa C01–C25 atendido por esta entrega

| Comentário | Situação após esta entrega |
|---|---|
| C05 (hipóteses/métrica primária/multiplicidade) | Implementado (F1 primário, sem Bonferroni, H1/H2/H3 operacionalizadas) — **resultados pendentes de execução**. |
| C12 (ROC/AUC/pontos operacionais) | Implementado (`roc.py`) — resultados pendentes de execução. |
| C14 (protocolo publicado vs. prompt) | Já coberto pelo dossiê bibliográfico (§5.4); Tabela 26 esclarecida na seção 3.1 acima. Não resolvido por reexecução — é achado documental. |
| C15 (contorno vermelho/cor) | Fidelidade do contorno já confirmada pela auditoria anterior; disponibilidade de cor nos pareceres tem script pronto (seção 3.2) — resultado pendente de execução. |
| C16 (triagem com indeterminado) | Implementado (`triage.py`) — resultados pendentes de execução. |
| C18 (comparação principal sob abstenção) | Implementado (seleção seletiva da CNN em cobertura equivalente, `contrasts.py`) — resultados pendentes de execução. |
| C19 (avaliação humana/LLM julgador) | **Em espera, não tocado**, conforme instrução. |
| C22/C23 (discussão/conclusão) | Fora do escopo desta frente (chat D). |
| C25 (repetibilidade) | Preparação completa (amostra, manifesto, comandos, orçamento aproximado) — **nenhuma chamada feita**; execução aguarda autorização explícita. |

Demais comentários (C01–C04, C06–C11, C13, C17, C20, C21, C24) não são
de responsabilidade desta frente experimental (ver
`Plano_Execucao_Revisao_Pre_Defesa.md`, atribuições dos chats C/D).
