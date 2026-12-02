# 37 — Implementação do complemento dos cinco eixos (adaptação ao protocolo final)

Implementação aprovada pelo pesquisador em 2026-11-26, sobre o
levantamento `docs/reconstruction/36_five_axes_vs_qualitative_review_scope_survey.md`.
**Nenhum comando foi executado nesta entrega** (`feedback_no_autonomous_execution`):
código e testes foram escritos e lidos, nunca rodados por este agente.
A revisão qualitativa de fidelidade textual (300×4, conferência humana
de 40, commits `16c031e`/`9221a44`), os logs/manifestos/parsers
oficiais, os resultados quantitativos finais e o Grad-CAM **não foram
tocados** — tudo abaixo lê esses artefatos, nunca escreve neles.

Isto é uma **adaptação** dos cinco eixos da qualificação ao protocolo
final (contrato de decisão explícito, call logs reais, reprocessamento
oficial), **definida depois da coleta** — não uma reconstrução do
código original da qualificação (que não existe neste repositório) nem
uma afirmação de que os eixos "nunca existiram".

## 1. Correções aplicadas antes de codificar (apontadas pelo pesquisador)

1. **GPT/HAM_0000005 não é um caso problemático.** `decision_status=ok`
   e `decisao_final=indeterminado` é um **contrato válido e completo**.
   A divergência de `classified_status=nao_reconhecido` (heurística
   lexical v1, mecanismo totalmente separado) não contamina o contrato
   oficial. Corrigido em `36_...md` (seção de exemplos). A implementação
   (`src.evaluation.five_axes_complement.resolve_sumarizador_decisao_oficial`)
   usa exclusivamente `decisao_final` quando `decision_status=="ok"`;
   `classified_status`/`classified_status_v2` **nunca** são lidos como
   fallback — contrato ausente/inválido vai para a categoria própria
   `contrato_ausente_ou_invalido`, preservando `indeterminado` como
   resposta válida e distinta.
2. **Fórmula/pesos/domínios/limiares vêm dos PROMPTS reais**
   (`src/agents/agents.py`), nunca da `explicacao` que o modelo escreve
   — é exatamente essa prosa que está sendo auditada, não a fonte da
   regra. Citações exatas na seção 2 abaixo.
3. **Menzies não é "positivas menos negativas"** e **SPCL não é
   contagem simples de "sim"** — as regras reais (categórica para
   Menzies, soma ponderada 2/1 para SPCL) estão na seção 2, com a
   lacuna de especificação do Menzies preservada como
   `regra_nao_confirmada` (nunca forçada).

## 2. Regras localizadas nos prompts reais (fonte de verdade única)

| Método | Onde | Regra literal |
|---|---|---|
| ABCD | `src/agents/agents.py:399-415` | Pesos **1.3/0.1/0.5/0.5** (assimetria/bordas/cor/estruturas). `<4.75` benigna; `>4.75` e `<5.45` suspeita; `>5.45` maligna. **Os valores exatos 4.75 e 5.45 não estão cobertos por nenhuma das três frases** — lacuna de limite, preservada como `limite_ambiguo_nao_especificado_pelo_prompt`, nunca resolvida por escolha própria. Domínio por campo conforme o prompt: assimetria 0-2, bordas 0-8, cor 0-6 (1 ponto por cor presente, até 6), estruturas 0-5 (1 ponto por estrutura, até 5) — **diverge** do texto de `Field(description=...)` em `src/agents/schemas.py:10-13` ("Valor de 1 a 6"/"Valor de 1 a 5", limite inferior 1 em vez de 0); as duas fontes estão documentadas, nenhuma foi escolhida como "a correta". |
| Menzies | `agents.py:477-494` | Regra **categórica**, não soma: positivas≥1 **e** negativas_presentes==0 → melanoma; negativas_presentes==1 → suspeita (independente de positivas); positivas==0 **e** negativas_presentes==2 → benigna. **2 das 6 combinações não estão cobertas** pela frase do prompt: (positivas==0, negativas==0) e (positivas≥1, negativas==2) — ficam em `regra_nao_confirmada`. Achado adicional: o prompt pede **9** características positivas, mas `MenziesPositiveAnswer` (`schemas.py:17-27`) só tem **7** campos — 2 critérios do prompt ("Vários pontos/saliências azul-acinzentados", "Linhas ramificadas") não têm onde ser declarados estruturadamente; `positivas_count` é necessariamente sobre os 7 campos existentes. |
| SPCL | `agents.py:557-568` | Soma **ponderada**: critérios maiores (`padrao_de_pigmentacao_atipico`, `veu_azul_branco_irregular`, `vasos_atipicos`) = 2 pontos cada; menores (`padrao_de_reticulo_irregular`, `padrao_de_globulos_irregulares`, `hiperpigmentacao_localizada`, `regressao`) = 1 ponto cada. `≥3` → suspeita para melanoma; `<3` → menor probabilidade. **Protocolo de 2 níveis só** — nunca um terceiro nível "maligna"/"benigna" equivalente ao ABCD; preservado assim no "sentido" normalizado do Eixo 4 (SPCL nunca mapeia para `positivo`). |
| Sumarizador | `src/evaluation/explicit_decision_contract.py` | `decisao_final` só é válido quando `decision_status=="ok"` (constante `DECISION_STATUS_OK`). Nenhum fallback lexical. |

## 3. Fontes e seleção oficial (reaproveitadas, não reimplementadas)

Reusa integralmente `src.evaluation.stage6_sources` — mesmo
carregamento/seleção de tentativa oficial dos resultados quantitativos
finais, incluindo `merge_gemini_reprocessed_decisao_final` (reconciliação
do Gemini) e a seleção por `select_official_call_records` (mesma regra
usada pelo MedGemma/Qwen3-VL/GPT). Caminhos idênticos aos usados por
`scripts/prepare_qualitative_review_materials.py` (script já confiável,
em produção para a revisão qualitativa):

- Gemini: `full_scale_matrix/gemini-3.1-flash-lite/call_log_main.jsonl` + `.../reprocessing/call_log_main.decisao_final_reprocessed.jsonl`
- GPT: `full_scale_matrix/gpt-5.4-nano/call_log_main.jsonl` (sem reprocessamento)
- Qwen3-VL: `local_300_s2_subset_matrix/<modelo>/call_log_main.jsonl`
- MedGemma: `local_300_s2_subset_matrix/<modelo>/call_log_main.jsonl` **+ `full_scale_matrix/medgemma1.5_4b-it-q4_K_M/call_log_main.jsonl` (histórico, concatenado via `extra_call_log_paths`)** — correção da seção 9 abaixo; a versão anterior deste documento chamava esse segundo log de "tentativa abandonada", o que estava errado (ver `36_...md §2`, corrigido).

`scripts/run_five_axes_complement_survey.py` grava, **antes** de
interpretar qualquer resultado, uma reconciliação
(`reconciliacao_fonte_oficial.txt`): para cada modelo/papel, quantas das
300 lesões (restritas às estruturalmente disponíveis em S2, via
`load_s2_availability`) têm registro oficial com `call_status=="ok"`.
O pesquisador deve conferir esse arquivo antes de usar as demais saídas.

## 4. Implementação por eixo

### Eixo 1 — Estrutura
Por campo: `campo_ausente` (token não encontrado na estrutura),
`campo_vazio`, `sem_numero_inicial` (texto presente, sem número
reconhecível — não é "erro semântico", é limite do parser: nunca
chamado de correção semântica), `fora_do_dominio_prompt`, `ok`.
Separado de `call_status` (falha de chamada, nível de registro inteiro,
checado antes de qualquer extração por campo).

### Eixo 2 — Aritmética ABCD
`src.evaluation.five_axes_complement.analyze_abcd_record`. Extração via
tokenizador genérico de `str(PydanticModel)` (formato real confirmado em
`src/multiagent/vlm_direct.py`: `raw_text = str(result_dict.get(diag_key))`),
robusto a troca de aspas (`'`/`"`) quando o texto do modelo contém
apóstrofo, e a separador `' '` (nível de topo) vs `', '` (campos
aninhados, Menzies) — achado real durante os testes, documentado no
código.

Escore final declarado: prioridade para frase-âncora
("resultado final"/"pontuação final"/"soma ponderada" + número); só na
ausência de âncora cai para o número após o último `=` do texto
(heurística mais fraca, documentada como tal). **Nunca** confunde valor
intermediário com o final: se duas âncoras do texto declaram valores
numericamente diferentes, o escore fica `None`
(`nao_avaliavel_escore_final_nao_declarado_ou_ambiguo`), nunca escolhido
por posição.

Comparação sensível à precisão: a diferença numérica é arredondada à
mesma quantidade de casas decimais que o **escore final declarado**
apresenta (0 casas se escrito como inteiro, 1 casa se `"4.2"`, etc.) —
**sem** tolerância universal de 0,05. Categorias, podendo coexistir
(nunca forçadas a uma só): `componentes_sem_valor_numerico:<campos>`,
`<campo>_fora_do_dominio_prompt:valor=X`, mais o status de comparação
(`consistente`/`inconsistencia_aritmetica`/
`nao_avaliavel_componentes_insuficientes`/
`nao_avaliavel_escore_final_nao_declarado_ou_ambiguo`).

### Eixo 3 — Coerência escore/regra/classificação
Dois campos SEMPRE distintos e nunca substituídos um pelo outro:
`*_classificacao_declarada_texto` (palavra-chave benigna/suspeita/
maligna — ou melanoma/suspeita/benigna para Menzies — extraída da
`explicacao` do próprio agente) e `*_classificacao_derivada` (aplicando
a regra real do prompt aos componentes recomputados). Limite ABCD exato
preserva `limite_ambiguo_nao_especificado_pelo_prompt`; combinação
Menzies não coberta preserva `regra_nao_confirmada`. **Nenhum limiar de
nenhum agente é imposto ao sumarizador** — a relação com o sumarizador
só aparece no Eixo 4, como concordância/divergência, nunca como
"descumprimento".

### Eixo 4 — Concordância
**Definição analítica nova** (feita agora, após a coleta, não
pré-especificada em nenhum prompt/schema): normalização de "sentido"
(`positivo`/`intermediario`/`negativo`/`nao_extraivel`) para comparar
3 vocabulários distintos — documentada em
`five_axes_complement.py §6` com a tabela de mapeamento exata. SPCL
**nunca** mapeia para `positivo` (protocolo de 2 níveis, preservado).
Padrão dos 3 métodos: `unanimidade_binaria`, `unanimidade_intermediaria`
(caso raro: os 3 concordam em "intermediário"), `presenca_categoria_intermediaria`,
`divergente`, `classificacao_nao_extraivel_parcial` (prioridade sobre
os demais quando qualquer um dos 3 não é extraível — falha de extração
nunca é lida como "parecer ausente/inválido", são campos de proveniência
diferentes: ver `*_elegibilidade` registrado separadamente no CSV de
registros). "Concordância/divergência com o sumarizador" só é definida
quando há unanimidade interpretável (`unanimidade_binaria`/
`unanimidade_intermediaria`); nos demais padrões, só a distribuição da
decisão do sumarizador é reportada, sem inventar uma referência de
"concordância".

### Eixo 5 — Categoria de resposta × diagnóstico de referência
Crosstab `sumarizador_decisao_oficial` (melanoma/nao_melanoma/
indeterminado/contrato_ausente_ou_invalido) × `binary_target` real, por
modelo, **nunca agregado entre os 4 modelos**. `indeterminado` é uma
categoria própria no crosstab, nunca reinterpretada como ponto
intermediário de risco. Detalhamento por `dx` (subtipo) em CSV
suplementar separado. Nomeado explicitamente "frequência observada",
nunca "calibração probabilística" (não há score contínuo salvo para
nenhum dos 4 modelos — ver `36_...md §2`).

## 5. Denominadores

Para cada eixo × modelo, `denominadores_por_eixo.csv` reporta: `n_lesoes_300`
(população de referência fixa), `n_elegivel_chamada_ok` (passou o
`call_status`), `n_sem_registro_ou_falha_chamada`,
`n_avaliavel` (dentre os elegíveis, produziu uma classificação
derivada/escore comparável), `n_nao_avaliavel_apos_elegivel` com o
detalhamento de motivos (`motivos_nao_avaliavel`). Nenhum caso é
excluído silenciosamente — quem não é `ok`/`avaliavel` aparece com seu
motivo específico, nunca descartado da contagem de 300.

## 6. Limitações conhecidas (declaradas, não escondidas)

- Extração do escore final declarado do ABCD é heurística textual
  (âncora de frase); modelos que fogem desse padrão de fala ficam em
  `nao_avaliavel_escore_final_nao_declarado_ou_ambiguo` — a taxa real
  desse "não avaliável" só será conhecida depois da execução.
- Limiar real de Menzies para "suspeita"/"melanoma"/"benigna" é a regra
  categórica do prompt, não um valor numérico único — não existe
  "limiar" no mesmo sentido do ABCD/SPCL; isso está documentado, não
  inventado.
- A normalização de "sentido" (Eixo 4) é uma escolha analítica desta
  entrega, não um vocabulário pré-existente no pipeline — relatada como
  tal, sujeita a revisão do pesquisador.
- `fora_do_dominio_prompt` usa o domínio do PROMPT (0 como mínimo de
  cor/estruturas); isso **diverge** do texto do `Field()` do schema
  (mínimo 1) — ambos ficam documentados, nenhum "corrige" o outro.
- Não testado em execução real (só exemplos controlados, `tests/evaluation/test_five_axes_complement.py`) — taxas de `nao_avaliavel`/`regra_nao_confirmada`/`limite_ambiguo` nas 300×4 lesões reais são desconhecidas até a execução.

## 7. Correspondência final com os cinco eixos originais

| Eixo original | Esta implementação |
|---|---|
| 1. Conformidade estrutural | `*_elegibilidade` (nível de registro) + `*_<campo>_status` (nível de campo) em `registros_eixo1_2_3.csv` |
| 2. Consistência aritmética ABCD | `abcd_recomputado`/`abcd_declarado`/`abcd_comparacao_status`/`abcd_achados` |
| 3. Aderência ao limiar declarado | `*_classificacao_declarada_texto` vs `*_classificacao_derivada` (nunca substituída), por método |
| 4. Concordância inter-métodos | `eixo4_concordancia_detalhe.csv` + `eixo4_agregado_por_modelo.csv` |
| 5. Calibração/frequência da incerteza | `eixo5_categoria_x_referencia_por_modelo.csv` + `eixo5_detalhe_por_dx.csv` (frequência observada, não calibração probabilística) |

## 8. Comandos para o pesquisador executar

Testes com exemplos controlados (extração ambígua, pesos distintos
ABCD/SPCL, arredondamento sensível à precisão, regra Menzies incompleta,
limites exatos, contrato oficial sem fallback):

```
python -m pytest tests/evaluation/test_five_axes_complement.py -v
```

Execução da pesquisa sobre as 300×4 lesões reais (lê call logs/manifestos
oficiais já existentes; escreve só em `experiments/evaluation/five_axes_complement/`,
diretório novo):

```
python scripts/run_five_axes_complement_survey.py
```

Saídas esperadas em `experiments/evaluation/five_axes_complement/`:
`reconciliacao_fonte_oficial.txt` (conferir primeiro),
`registros_eixo1_2_3.csv`, `eixo4_concordancia_detalhe.csv`,
`eixo4_agregado_por_modelo.csv`, `eixo5_categoria_x_referencia_por_modelo.csv`,
`eixo5_detalhe_por_dx.csv`, `denominadores_por_eixo.csv`.

Nenhum desses comandos foi rodado por este agente. Se a execução real
encontrar um erro (estrutura de texto inesperada em algum dos 4
modelos, por exemplo), isso deve ser reportado antes de qualquer
interpretação dos números — o script foi desenhado para nunca lançar
excessão silenciosa em caso de estrutura inesperada (cai em
`nao_avaliavel`/`campo_ausente`), mas erros de carregamento de arquivo
(caminho errado, formato de manifesto diferente do esperado) ainda
podem ocorrer e devem ser corrigidos antes de confiar nos resultados.

## 9. Correções pós-execução real (2026-11-26, apontadas pelo pesquisador)

A primeira execução real revelou 4 problemas, todos corrigidos nesta
rodada (`PARSER_VERSION=five_axes_complement_v2_2026_11_26_correcoes_reconciliacao`):

1. **MedGemma 83 vs 90 decisões binárias**: faltava o log histórico
   `full_scale_matrix/medgemma1.5_4b-it-q4_K_M/call_log_main.jsonl`
   (22 das 300 lesões têm sua tentativa oficial de summary/S2 só ali —
   mesma regra já usada por `scripts/run_final_quantitative_analysis_v2_wilson.py:100-120`).
   Adicionado como `extra_call_log_paths`. A reconciliação deixou de
   ser uma simples listagem de `call_status` e passou a comparar
   tp/tn/fp/fn/n_binary automaticamente contra
   `experiments/evaluation/final_quantitative_analysis_v2_wilson/matrizes_confusao.csv`
   (fechamento oficial, só lido) para os 4 modelos — grava
   `RECONCILIACAO_GERAL: NAO CONCLUIDA` explicitamente se houver
   qualquer divergência, nunca declara sucesso por omissão.
2. **Qwen3-VL/MedGemma zero avaliáveis**: confirmado por inspeção direta
   dos call logs reais — modelos locais via Ollama não usam
   `with_structured_output` (`raw_response_text` é prosa livre em
   markdown, não `str(PydanticModel)`); MedGemma adicionalmente
   concatena um bloco de pensamento (`<unused94>thought...<unused95>`).
   Adicionado: (a) `src.evaluation.response_template_extraction.extract_final_answer`
   aplicado antes de qualquer extração (remove o bloco quando presente,
   passagem neutra quando ausente); (b) extratores de fallback em
   markdown para ABCD/Menzies/SPCL, com `serialization_format`
   registrado por registro (`pydantic_repr`/`markdown_prosa`/
   `formato_nao_reconhecido`/ausente). Nenhum conteúdo foi alterado,
   só a forma de leitura.
3. **Concordância**: a agregação do Eixo 4, no caso de unanimidade
   binária dos 3 métodos, agora separa 4 categorias mutuamente
   exclusivas e exaustivas (`n_sumarizador_concordante`,
   `n_sumarizador_decisao_binaria_oposta`, `n_sumarizador_indeterminado`,
   `n_sumarizador_ausente_ou_invalido`) em vez de um único "diverge" que
   misturava indeterminação com oposição binária. `eixo4_concordancia_detalhe.csv`
   agora também grava as classificações declaradas E derivadas de cada
   método lado a lado com o `sentido` normalizado, e uma coluna
   `base_da_normalizacao="classificacao_derivada"` explícita.
4. **ABCD/HAM_0000019 recomputava 5,7 mas extraía declarado "2"**: a
   âncora "soma ponderada" capturava o primeiro número do detalhamento
   passo-a-passo ("soma ponderada: Assimetria (**2** * 1.3 = 2.6)..."),
   não o resultado final. Removida da lista de âncoras imediatas;
   "soma total"/"soma ponderada" agora caem no fallback do último `=`
   do texto, que resolve corretamente para 5.7. Teste de regressão
   adicionado com o texto real.

Testes de regressão para os 4 pontos em
`tests/evaluation/test_five_axes_complement.py` (inclui texto real
capturado dos call logs, não só sintético).
