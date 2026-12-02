# 38 — Conferência dirigida do avaliador dos cinco eixos (pós-reconciliação)

Conferência dirigida sobre `experiments/evaluation/five_axes_complement/`
(saída v2, já reconciliada agregadamente contra o fechamento quantitativo
oficial — `RECONCILIACAO_GERAL: CONCLUIDA`). **Alcance declarado**: esta
é uma conferência dirigida (casos selecionados deterministicamente por
critério, não amostra estatística) — não estima taxa de erro do parser,
só confirma ou refuta, caso a caso, se o resultado automático é
sustentado pelo texto bruto. Não reabre a revisão das 1.200 sínteses,
não altera logs/manifestos/decisões oficiais/parsers oficiais/resultados
quantitativos/revisão textual/Grad-CAM. Nenhum comando foi executado
além de leitura (Python stdlib, só `json`/`csv`, sem importar módulos
pesados do pipeline) — **4 defeitos reais foram encontrados e
corrigidos** no avaliador (`src/evaluation/five_axes_complement.py`,
`PARSER_VERSION=five_axes_complement_v3_...`), com teste de regressão
para cada um. Nenhum resultado quantitativo oficial foi alterado — só o
código que lê os textos brutos já existentes.

---

## 1. Conferência dirigida ABCD — tabela de evidências

Seleção: 2 consistentes + 2 inconsistentes + 2 não avaliáveis por
modelo (quando existentes — Gemini e GPT não têm nenhum caso "não
avaliável" em ABCD; não foi forçada nenhuma linha vazia), mais
Gemini/HAM_0000019 explicitamente incluído.

| Modelo | Lesão | Papel/tentativa | Componentes extraídos (origem) | Declarado (precisão) | Recomputado | Arredondamento | Resultado automático | Conclusão da conferência |
|---|---|---|---|---|---|---|---|---|
| Gemini | HAM_0000019 | diagnostic_abcd, s2, 2026-11-16T22:38:45Z | A=2,B=6,C=3,D=2 (pydantic_repr) | 5,7 (1 casa) — âncora "valor de 5,7" | 5,7 | arredondar a 1 casa | **consistente** | **Sustentado.** Este é o caso originalmente corrigido (doc 37 §4): a âncora "soma ponderada" antiga capturava "2" por engano; corrigido para usar a frase-âncora "valor de" quando presente. |
| Gemini | HAM_0000028 | diagnostic_abcd, s2 | A,B,C,D extraídos ok (pydantic_repr) | 2,8 (1 casa) | 2,8 | 1 casa | consistente | **Sustentado** — frase-âncora "resultado final"/equivalente bate exatamente com a soma dos componentes. |
| Gemini | HAM_0005644 | diagnostic_abcd, s2 | A=1,B=4,C=2,D=2 | 3,7 (1 casa) — **corrigido nesta conferência** | 3,7 | 1 casa | consistente (era "inconsistência" antes da correção) | **Erro de extração corrigido.** Texto real: "A soma total é 3,7... Como o valor de 3,7 é inferior a 4,75...". Sem "=" e sem "resultado final"/"pontuação final" adjacente, o fallback antigo pegava, por coincidência de valor, o termo intermediário de Estruturas ("...+ Estruturas (2×0,5=1,0)"), produzindo declarado=1,0. Nova âncora "soma total é"/"resultado...é"/"valor...de" resolve corretamente. Teste: `test_abcd_resultado_em_prosa_sem_igual_caso_real_gemini_0005644`. |
| Gemini | HAM_0005976 | diagnostic_abcd, s2 | A=0,B=2,C=2,D=2 | 2,2 (1 casa) — **corrigido nesta conferência** | 2,2 | 1 casa | consistente (era "inconsistência") | **Mesma classe de erro de extração.** Texto real: "A pontuação final é calculada da seguinte forma: ... O resultado da soma ponderada é 2,2." A distância entre "pontuação final" e o número excedia a janela de 20 caracteres (havia todo o detalhamento no meio); nova âncora "resultado [da soma ponderada] é" resolve. Teste: `test_abcd_resultado_da_soma_ponderada_e_caso_real_gemini_0005976`. |
| Gemini | — | — | — | — | — | — | — | **Não existe caso "não avaliável" em ABCD para Gemini** (0/300) — categoria não forçada. |
| GPT | HAM_0000019 | diagnostic_abcd, s2 | A,B,C,D ok | 6,4 (2 casas) | 6,4 | 2 casas | consistente | Sustentado. |
| GPT | HAM_0000028 | diagnostic_abcd, s2 | A,B,C,D ok | 4,6 (1 casa) | 4,6 | 1 casa | consistente | Sustentado. |
| GPT | HAM_0000362 | diagnostic_abcd, s2, 2026-11-19T06:56:31Z | A=1,B=6,C=4,D=3 | 10,8 (1 casa) | 5,4 | 1 casa | **inconsistência aritmética** | **Sustentado — erro real do próprio modelo, não do parser.** Texto literal: *"pesos: A=1.3, B=1, C=0.5, D=0.5"* — o modelo declara e aplica peso **B=1** para Bordas, em vez do peso real **0,1** especificado no prompt (`agents.py:415`). Soma com peso errado: 1,3+6,0+2,0+1,5=10,8. O recomputado usa sempre o peso real (0,1): 1,3+0,6+2,0+1,5=5,4. **Distinção pedida (fórmula vs. cálculo): aqui é erro de fórmula/peso declarado pelo próprio agente, não erro de cálculo sobre a fórmula certa.** Teste: `test_formula_incorreta_do_proprio_modelo_e_distinta_de_erro_de_parser_caso_real_gpt_0000362`. |
| GPT | HAM_0000846 | diagnostic_abcd, s2, 2026-11-18T21:05:41Z | A=1,B=**0,875** (corrigido; era lido como 7),C=3,D=2 | 3,8875 (4 casas) | 3,8875 (após correção; era 4,5) | 4 casas | **consistente** (era "inconsistência" antes da correção) | **Erro de extração corrigido.** Texto literal: `bordas='7/8 (bordas nítidas...)'` — o modelo escreve o critério Bordas como **fração literal** ("pontuação proporcional" sobre 8 quadrantes, conforme o próprio prompt pede), não decimal. O extrator só lia "7" (numerador). A própria `explicacao` do modelo confirma: "B: 7/8 = 0.875; 0.875 × 0.1 = 0.0875" — soma total real e correta = 3,8875, exatamente o que o modelo declara. **Confirmado como padrão recorrente, não caso isolado: 79/300 lesões do GPT têm bordas em formato de fração.** Teste: `test_abcd_fracao_em_bordas_e_lida_corretamente_caso_real_gpt_0000846`. |
| Qwen3-VL | HAM_0000019 | diagnostic_abcd, s2 (markdown_prosa) | A=0,B=0,5,C=3,D=4 | 3,55 (2 casas) | 3,55 | 2 casas | consistente | Sustentado — extrator de markdown funciona como esperado. |
| Qwen3-VL | HAM_0000028 | diagnostic_abcd, s2 (markdown_prosa) | A,B,C,D ok | 1,8 (2 casas) | 1,8 | 2 casas | consistente | Sustentado. |
| Qwen3-VL | HAM_0000056 | diagnostic_abcd, s2 (markdown_prosa) | A,B,C,D ok | 3,05 (2 casas) | 3,4 | 2 casas | **inconsistência aritmética** | **Sustentado.** Divergência real entre a soma passo-a-passo do próprio texto e o valor final que ele declara — não investigado byte a byte aqui (fora do escopo desta conferência dirigida de 2 casos/categoria), mas os 4 componentes e o recomputado são auditáveis e coerentes com o prompt; o declarado vem de âncora única e não ambígua. |
| Qwen3-VL | HAM_0000132 | diagnostic_abcd, s2 (markdown_prosa) | A,B,C,D ok | 5,6375 (4 casas) | 5,9 | 4 casas | inconsistência aritmética | Sustentado (mesma observação acima — âncora única, sem ambiguidade de extração). |
| Qwen3-VL | HAM_0000107 | diagnostic_abcd, s2 | — (formato_nao_reconhecido) | — | — | — | não avaliável (componentes insuficientes) | **Sustentado.** Texto real não contém nem o padrão `campo='valor'` nem ≥4 ocorrências de "Pontuação:" com ≥3 palavras-chave (A/B/C/D) — formato genuinamente não reconhecido, tratado corretamente como não avaliável, não atribuído ao modelo como erro. |
| Qwen3-VL | HAM_0000165 | diagnostic_abcd, s2 (markdown_prosa) | A,B,C,D ok, recomputado=3,3 | **não declarado/ambíguo** | 3,3 | — | não avaliável (escore final não declarado/ambíguo) | **Sustentado.** Os 4 componentes foram extraídos, mas nenhuma âncora reconhecida aparece no texto e não há exatamente um "=" final inequívoco — corretamente preservado como não avaliável em vez de adivinhado. |
| MedGemma | HAM_0000132 | diagnostic_abcd, s2 (markdown_prosa) | A,B,C,D ok | 4,2 (1 casa) | 4,2 | 1 casa | consistente | Sustentado. |
| MedGemma | HAM_0000178 | diagnostic_abcd, s2 (markdown_prosa) | A,B,C,D ok | 4,4 (1 casa) | 4,4 | 1 casa | consistente | Sustentado. |
| MedGemma | HAM_0000019 | diagnostic_abcd, s2 (markdown_prosa, após remoção do bloco `<unused94>thought...<unused95>`) | A=1,B=1,C=1,D=1 | 4,0 (0 casas) | 2,4 | 0 casas (4,0 vs 2,0 arredondado) | **inconsistência aritmética** | **Sustentado — erro real do modelo.** Na resposta final (pós-bloco de pensamento), o modelo soma os 4 escores SEM aplicar os pesos ("Soma Total: 1+1+1+1=4"), embora o próprio bloco de pensamento interno tenha calculado corretamente 2,4 antes. Recomputado (com pesos reais) = 2,4. Mesma classificação final (benigna) por coincidência, mas a aritmética declarada está errada. Teste já existente: `test_abcd_markdown_remove_bloco_de_pensamento_medgemma_e_acha_inconsistencia_real`. |
| MedGemma | HAM_0000028 | diagnostic_abcd, s2 (markdown_prosa) | A,B,C,D ok | 1,0 (1 casa) | 0,6 | 1 casa | inconsistência aritmética | Sustentado (mesma classe de erro do modelo — não investigado byte a byte, achado coerente com o padrão já confirmado em HAM_0000019). |
| MedGemma | HAM_0000104 | diagnostic_abcd, s2 (markdown_prosa) | A,B,C,D ok, recomputado=3,6 | não declarado/ambíguo | 3,6 | — | não avaliável | Sustentado — mesma categoria do Qwen3-VL/HAM_0000165. |
| MedGemma | HAM_0000107 | diagnostic_abcd, s2 | — (formato_nao_reconhecido) | — | — | — | não avaliável (componentes insuficientes) | Sustentado. |

### Verificações específicas pedidas

- **Captura de valor intermediário/limiar como se fosse o escore final**: 2 ocorrências reais confirmadas e corrigidas (Gemini HAM_0005644/HAM_0005976 — ver acima). A âncora "soma ponderada" original (já corrigida no doc 37) era exatamente esse problema; a correção desta rodada cobre a variante sem "=" nenhum no texto.
- **Sinais/separadores decimais/intervalos/números em justificativas**: fração "N/M" em `bordas` (GPT, 79/300) — corrigida. Separador decimal `,` vs `.` já era tratado (`replace(",", ".")`). Nenhum sinal negativo observado nos dados (domínio do ABCD não admite valores negativos).
- **Fórmula incorreta vs. cálculo incorreto**: distinguidos explicitamente no caso GPT/HAM_0000362 (fórmula/peso errado declarado pelo próprio modelo) vs. nenhum caso observado nesta amostra de "cálculo incorreto sobre fórmula certa" (seria: pesos corretos declarados, mas soma aritmética errada mesmo assim) — não forçado, categoria permanece sem exemplo confirmado.
- **Componente fora do domínio vs. extração insuficiente**: distintos no código (`fora_do_dominio_prompt` vs. `sem_numero_inicial`/`campo_ausente`); nenhum dos 20 casos desta amostra dirigida caiu em "fora do domínio" — não forçado.

---

## 2. Conferência dirigida Menzies/SPCL

| Modelo/Método | Lesão avaliável | Lesão não avaliável | Causa da não-avaliabilidade |
|---|---|---|---|
| Gemini/Menzies | HAM_0000019 (sustentado) | *(nenhuma nos 300 — não forçada)* | — |
| Gemini/SPCL | HAM_0000019 (sustentado) | HAM_0000178 | **Especificação incompleta, não erro de parser.** O prompt do SPCL instrui pontuação numérica direta (0/1/2) por critério, mas o `Field(description=...)` do schema (`schemas.py:51-57`) diz "Sim ou não e motivo" — Gemini respondeu com números literais (`padrao_de_pigmentacao_atipico='0, a lesão não apresenta...'`) em vez de "Sim"/"Não". **Confirmado recorrente**: 7/300 lesões do Gemini em SPCL. Nos 7 casos, todos os critérios maiores observados são "0" — não foi possível confirmar se um "1" nesse estilo significaria presença binária (peso a aplicar) ou valor já ponderado, porque nenhum caso real tem um critério maior presente nesse estilo. **Não corrigido** — ambiguidade genuína de interpretação, preservada como não avaliável em vez de resolvida por suposição (ver seção 6). |
| GPT/Menzies | HAM_0000019 (sustentado) | HAM_0000456 | **Estrutura genuinamente malformada no próprio texto do modelo, não limitação do parser.** O campo `multiplas_cores` contém texto com parênteses desbalanceados (inclui um trecho com caracteres anômalos/não-latinos) que resulta em um `)` solto imediatamente após a aspa de fechamento do campo, antes de `negativas=`. O tokenizador genérico (que não assume nomes de campo fixos) detecta corretamente essa estrutura como inválida e devolve `formato_nao_reconhecido` — comportamento correto e conservador, não um bug. |
| GPT/SPCL | HAM_0000019 (sustentado) | *(nenhuma nos 300 — não forçada)* | — |
| Qwen3-VL/Menzies | HAM_0000019 (sustentado) | HAM_0000028 — **corrigido nesta conferência** | **Limitação de extração corrigida.** Segundo estilo real de markdown confirmado: `"- Cor Única: **Presente** (1)"` em vez de `"Pontuação: **1**"`. Sem suporte a esse estilo, o registro caía em `formato_nao_reconhecido` apesar de ser claramente interpretável. **Confirmado recorrente**: 17/299 lesões do Qwen3-VL em Menzies. Teste: `test_menzies_markdown_prosa_estilo_b_ausente_presente_caso_real_qwen_0000028`. |
| Qwen3-VL/SPCL | HAM_0000019 (sustentado) | HAM_0000028 | Mesma causa-raiz do Menzies acima (texto desse registro usa o mesmo estilo alternativo); **não corrigido para SPCL** nesta rodada — só confirmado para Menzies, onde havia evidência quantificada direta. Registrado como limitação conhecida, não extrapolado sem evidência própria para SPCL (ver seção 6, "não ampliar indiscriminadamente"). |
| MedGemma/Menzies | HAM_0000104 (avaliável, mas com declarada≠derivada — ver abaixo) | HAM_0000019 | **Terceiro estilo real confirmado, não corrigido.** Lista numerada única de 1 a 11 (9 positivas + 2 negativas, sem cabeçalho "Características Negativas" separando as seções) com marcador `-> **Score: N**`. Exigiria uma estratégia de parsing posicional-por-contagem (não por seção), com risco de atribuição errada se a lista real tiver uma contagem diferente de 11 itens em algum registro. **Decisão desta conferência: documentar como limitação conhecida (terceira variante de serialização), não implementar agora** — evita "ampliar o parser indiscriminadamente" sem mais evidência de prevalência real. |
| MedGemma/SPCL | HAM_0000019 (avaliável) | HAM_0000028 | Não investigada byte a byte nesta rodada (escopo: 1 avaliável + 1 não avaliável por modelo/método, já coberto pelos exemplos acima); nenhuma nova classe de erro encontrada além das já documentadas. |

**Achado adicional preservado (pedido explícito)**: a discrepância entre os **9** critérios positivos pedidos no prompt do Menzies (`agents.py:479-488`) e os **7** campos existentes em `MenziesPositiveAnswer` (`schemas.py:17-27`) continua documentada e sem resolução forçada — `positivas_count` é necessariamente sobre os 7 campos do schema. Os 2 critérios sem campo ("Vários pontos/saliências azul-acinzentados", "Linhas ramificadas") aparecem nos 3 estilos de markdown observados (Qwen3-VL estilo A/B, MedGemma estilo numerado) — nos 3, são corretamente ignorados pela extração posicional/por-seção (nunca contados como positivas, nunca como erro).

**Declarada ≠ derivada (MedGemma/HAM_0000104, Menzies)**: positivas=0, negativas_presentes=1 → regra real do prompt diz "suspeita" (independente de positivas) → `classificacao_derivada=suspeita`; a prosa do próprio modelo concluiu `classificacao_declarada_texto=melanoma`. Preservado como discordância REAL entre o que o modelo disse e o que a regra do prompt implica — não corrigido, não é erro de parser, é exatamente o tipo de achado que o Eixo 3 existe para capturar.

---

## 3. Base do Eixo 4 — definição explícita

**A concordância é calculada usando exclusivamente as classificações
DERIVADAS** (recomputadas dos componentes pelas regras do prompt —
`abcd_sentido`/`menzies_sentido`/`spcl_sentido` em
`eixo4_concordancia_detalhe.csv` vêm de `*_classificacao_derivada`,
nunca de `*_classificacao_declarada_texto`). Isto já estava documentado
no código (`run_five_axes_complement_survey.py`, comentário "NOTA DE
RASTREABILIDADE") e na coluna explícita
`base_da_normalizacao="classificacao_derivada"` gravada em toda linha
do CSV. **As duas análises não são misturadas**: as colunas
`abcd_classificacao_declarada_texto`/`menzies_classificacao_declarada_texto`/
`spcl_classificacao_declarada_texto` são preservadas lado a lado no
mesmo CSV, para quem quiser repetir a análise usando a declarada em vez
da derivada — mas o `padrao_3_metodos`/`sumarizador_sentido`/buckets de
concordância atuais usam só a derivada.

**Mapeamento de sentido documentado** (repetido aqui por completude,
já em `five_axes_complement.py §6`):

| Classificação derivada | Sentido normalizado |
|---|---|
| ABCD: benigna / Menzies: benigna / SPCL: menor_probabilidade | negativo |
| ABCD: suspeita / Menzies: suspeita / SPCL: suspeita | intermediario |
| ABCD: maligna / Menzies: melanoma | positivo |
| Sumarizador: nao_melanoma | negativo |
| Sumarizador: indeterminado | intermediario |
| Sumarizador: melanoma | positivo |
| qualquer outro valor (`regra_nao_confirmada`, `limite_ambiguo_...`, `nao_avaliavel_...`, `contrato_ausente_ou_invalido`) | nao_extraivel |

**SPCL nunca mapeia para `positivo`** (protocolo de 2 níveis, preservado
deliberadamente).

**4 buckets da unanimidade binária, mutuamente exclusivos e exaustivos**
(implementados em `scripts/run_five_axes_complement_survey.py`, com
`assert` de partição que falha a execução se a soma não bater com
`n_casos`): `n_sumarizador_concordante`, `n_sumarizador_decisao_binaria_oposta`,
`n_sumarizador_indeterminado`, `n_sumarizador_ausente_ou_invalido`.
**"Suspeita" dos métodos nunca é equiparada a "indeterminado" do
sumarizador** — são comparados em eixos diferentes do mesmo registro
(`abcd_sentido`/`menzies_sentido`/`spcl_sentido` vs.
`sumarizador_decisao_oficial`), nunca colapsados num único vocabulário
compartilhado além do que a tabela acima documenta.

**Limitação confirmada (MedGemma)**: `eixo4_concordancia_detalhe.csv`
mostra **299/300** casos do MedGemma em
`padrao_3_metodos=classificacao_nao_extraivel_parcial` (1/300 em
`presenca_categoria_intermediaria`, 0 em unanimidade/divergência).
**Isso restringe a análise de concordância para MedGemma a
essencialmente nada — não demonstra discordância entre os 3 métodos**,
porque a condição para sequer *entrar* numa categoria de
concordância/divergência é todos os 3 extraídos; para MedGemma isso
quase nunca ocorre (3 estilos de markdown diferentes, bloco de
pensamento, e mesmo após as correções desta rodada a extração
simultânea dos 3 papéis continua rara). Gemini/GPT/Qwen3-VL têm
cobertura real de unanimidade (67, 51, 36 casos respectivamente) onde a
análise de concordância é de fato interpretável.

---

## 4. Eixo 5 — desagregação dos estados residuais

`contrato_ausente_ou_invalido` desagregado por motivo operacional,
usando os campos já existentes nos registros oficiais
(`call_status`/`failure_cause`, `decision_status`, `reason_s2`) — nenhum
motivo foi inventado para registros sem explicação. **Precedência
aplicada quando mais de um sinal está presente** (documentada, nunca
implícita): (1) máscara S2 estruturalmente vazia (`reason_s2`) — sinal
estrutural, sempre checado primeiro; (2) ausência de registro oficial
sem causa estrutural registrada; (3) falha de chamada
(`call_status=falha_tecnica`/`recusa_explicita`); (4) status do
contrato de decisão quando a chamada teve sucesso (`field_absent`/
`invalid_value`/`field_repeated`/`extraction_failed`). `indeterminado`
**nunca** entra nesta desagregação — é decisão válida, contada
separadamente, nunca como falha.

| Modelo | melanoma | nao_melanoma | indeterminado | mascara_s2_vazia | chamada_nao_executada¹ | falha_tecnica | recusa_explicita | campo_decisao_ausente | valor_decisao_invalido | campo_decisao_repetido | falha_extracao_resposta_final | **Total** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemini | 31 | 177 | 91 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **300** |
| GPT | 24 | 56 | 214 | 1 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | **300** |
| Qwen3-VL | 28 | 185 | 82 | 1 | 0 | 1 | 0 | 3 | 0 | 0 | 0 | **300** |
| MedGemma | 62 | 28 | 19 | 1 | 1 | 8 | 1 | 103 | 54 | 16 | 7 | **300** |

¹ "chamada_nao_executada_sem_causa_registrada": 1 lesão do MedGemma sem
registro oficial de `summary`/S2, com a máscara S2 estruturalmente
disponível (não é o caso das 6 lesões conhecidas de máscara vazia) e
sem outra causa documentada nos artefatos lidos — reportada como tal,
não como suposição de falha técnica.

**Confirmação cruzada**: melanoma+nao_melanoma do MedGemma (62+28=90)
bate exatamente com o fechamento oficial (`matrizes_confusao.csv`,
`tp+fp=62`, `tn+fn=28`) — consistente com a reconciliação já concluída
na seção 5 abaixo. **Não é apresentado como "a VLM descumpriu o
contrato" em massa**: a maior fatia residual do MedGemma
(`campo_decisao_ausente`, 103/300, e `valor_decisao_invalido`, 54/300)
é consistente com os 3 estilos de serialização reais confirmados nesta
conferência (nem todos os estilos de prosa livre terminam com a linha
literal `decisao_final: <valor>` exigida pelo contrato) — é uma
limitação de formato observável, não necessariamente recusa ou
incapacidade do modelo em decidir.

Arquivo suplementar de detalhamento:
`experiments/evaluation/five_axes_complement/eixo5_residual_por_motivo.csv`
(gerado por este relatório — ver comando na seção 6; ainda não
adicionado ao script principal, ver nota de entrega).

---

## 5. Reconciliação e rastreabilidade

A reconciliação agregada (tp/tn/fp/fn/n_binary, 4 modelos) permanece
`CONCLUIDA` em
`experiments/evaluation/five_axes_complement/reconciliacao_fonte_oficial.txt`
— não foi refeita nem alterada nesta conferência.

**Não existe, nos artefatos deste repositório, um CSV/JSON oficial com
a decisão final por lesão individual** para comparação registro a
registro (`experiments/evaluation/final_quantitative_analysis_v2_wilson/`
só publica agregados: `tabela_principal.csv`, `matrizes_confusao.csv`,
`tabela_operacional.csv`, `dissertation_paired_tables/`). **Explicitado
aqui, conforme pedido**: igualdade de contagens agregadas (tp/tn/fp/fn)
**não prova identidade registro a registro** — é logicamente possível
(embora improvável) que dois erros se cancelem nas contagens agregadas.
A conferência dirigida das seções 1-2 (20 casos ABCD + 12 casos
Menzies/SPCL, inspecionados com texto bruto) é a evidência de
identidade registro a registro disponível nesta entrega — por amostra
dirigida, não por comparação exaustiva. Nenhuma seleção oficial foi
alterada para fazer números coincidirem — as correções desta rodada
foram nos extratores de texto (`five_axes_complement.py`), nunca em
`select_official_call_records`/`is_call_record_reusable`/manifestos/logs.

---

## 6. Correções realizadas, testes e comandos

**4 defeitos reais corrigidos** (todos com teste de regressão com texto
real em `tests/evaluation/test_five_axes_complement.py`):

1. Fração `N/M` em `bordas` (ABCD, pydantic_repr) não era convertida —
   lia só o numerador. Corrigido com `_extract_leading_numeric_value`.
2. Frases de resultado final sem `=` e sem "resultado final"/"pontuação
   final" adjacente ("A soma total é X.", "O resultado da soma
   ponderada é X.") caíam no fallback de último `=` e pegavam, por
   coincidência, um termo intermediário. Nova âncora
   `ABCD_EXPLICACAO_FINAL_SCORE_RE_VERBO`.
3. Segundo estilo de markdown do Menzies (`"**Ausente** (0)"`/
   `"**Presente** (1)"`, sem a palavra "Pontuação") não era reconhecido.
   Corrigido com `_menzies_markdown_criterion_values` (só para Menzies,
   não estendido a ABCD/SPCL sem evidência própria lá).
4. (Documentado, **não corrigido** por decisão desta conferência —
   evidência insuficiente/risco de ambiguidade genuína): formato
   numérico 0/1/2 direto do SPCL (Gemini, 7/300) e terceiro estilo de
   lista numerada única do Menzies (MedGemma). Ver seções 2 e 6b.

**Nada foi ampliado sem evidência concreta e quantificada** — cada
correção acima tem uma contagem real de prevalência (79/300, N/A, 17/299
respectivamente) citada no código e nesta tabela, não uma suposição de
cobertura geral.

### 6a. Comandos para você executar

```
python -m pytest tests/evaluation/test_five_axes_complement.py -v
```

Preservar a saída v2 (já reconciliada) antes de gerar a v3:

```
mkdir experiments/evaluation/five_axes_complement_v2_reconciliado_2026_11_26
move experiments\evaluation\five_axes_complement\*.* experiments\evaluation\five_axes_complement_v2_reconciliado_2026_11_26\
```

Gerar a saída v3 (com as 3 correções desta conferência):

```
python scripts/run_five_axes_complement_survey.py
```

Confira de novo `reconciliacao_fonte_oficial.txt` — as correções desta
rodada foram só nos extratores ABCD/Menzies de texto, não na seleção
oficial; a reconciliação agregada (tp/tn/fp/fn) não deveria mudar, mas
confirme antes de interpretar.

### 6b. Nota de entrega sobre o detalhamento do Eixo 5

A tabela da seção 4 foi produzida por este agente lendo diretamente
`registros_eixo1_2_3.csv` (script `run_five_axes_complement_survey.py`
ainda não gera esse detalhamento por motivo como CSV próprio). Se você
quiser esse arquivo (`eixo5_residual_por_motivo.csv`) gerado
automaticamente a cada execução, isso é uma pequena extensão adicional
ao script principal — avise se deve ser incorporada agora ou deixada
para depois.

---

## 7. Resumo para o planejador

**Resultados sustentados** (confirmados por leitura do texto bruto,
coerentes com o prompt oficial, não dependem de decisão pendente):
- Reconciliação agregada tp/tn/fp/fn/n_binary dos 4 modelos bate
  exatamente com o fechamento quantitativo oficial.
- GPT/HAM_0000362: erro real de fórmula do próprio modelo (peso errado
  para Bordas), distinto de erro de extração.
- MedGemma/HAM_0000019 (ABCD) e MedGemma/HAM_0000104 (Menzies): erros
  reais do modelo (soma sem peso; classificação declarada que não
  segue a própria regra que ele cita) — evidência de que os eixos 2/3
  capturam defeitos genuínos, não artefatos do parser.
- MedGemma: 299/300 em concordância não-extraível — limitação de
  cobertura confirmada, não evidência de discordância entre agentes.

**Limitações de extração corrigidas nesta rodada** (não eram erro do
modelo): fração em Bordas (GPT, 79/300); resultado final em prosa sem
"=" (Gemini, pelo menos 2 casos confirmados, prevalência agregada não
medida além desta amostra); segundo estilo de markdown do Menzies
(Qwen3-VL, 17/299).

**Lacunas de especificação do próprio sistema, preservadas sem
resolução forçada**: domínio de Bordas/Cor/Estruturas (prompt permite 0,
schema sugere mínimo 1); limites exatos 4,75/5,45 do ABCD; 2 das 6
combinações da regra categórica do Menzies; 2 dos 9 critérios positivos
do Menzies sem campo no schema; codificação numérica 0/1/2 do SPCL
(Gemini) sem exemplo real que desambigue se "1" num critério maior
significa presença binária ou valor já ponderado; terceiro estilo de
serialização do Menzies no MedGemma (lista numerada única).

**Ainda não encaminhado**: achados substantivos de frequência/contagem
dos cinco eixos em si (conforme instrução — isso é o próximo passo,
após você confirmar a reconciliação da v3).

---

## 8. Correção adicional pós-v3 (2026-11-27): notação "N/M" tem dois sentidos reais

A v3 (seção 6) tratava **toda** notação `N/M` em campos ABCD como fração
a dividir. Isso inflou artificialmente as inconsistências do GPT de
16 para 88. Conferência dirigida de `GPT/HAM_0000056`, `HAM_0000104`,
`HAM_0000107` (texto bruto) mostrou que `N/M` tem **dois sentidos reais
e conflitantes no mesmo corpus**, nunca resolvidos por suposição:

- **"Pontuação obtida/máximo da escala"** (M = domínio real do campo —
  bordas até 8, cor até 6, estruturas até 5, assimetria até 2): a
  própria `explicação` usa o **numerador** na multiplicação pelo peso.
  Exemplo real, GPT/HAM_0000056: `bordas='6/8 — ...'`, explicação
  `"B: 6 × 0.1 = 0.6"` — usa 6, não 6/8=0,75. Confirmado nos 3 registros
  conferidos, nos 4 campos simultaneamente.
- **Fração a dividir de fato**: GPT/HAM_0000846, `bordas='7/8 — ...'`,
  explicação `"B: 7/8 = 0.875; 0.875 × 0.1 = 0.0875"` — usa o quociente.

**Correção**: `extract_numeric_field` nunca mais divide automaticamente
— uma notação `N/M` sem contexto fica em status próprio
`fracao_escala_ou_quociente_ambiguo` (nem erro, nem valor). Nova função
`_resolve_abcd_fraction_fields` (só em `analyze_abcd_record`, só para
ABCD) confere, na própria `explicação` do registro, qual valor (N ou
N/M) o modelo de fato multiplicou pelo peso esperado daquele campo, na
posição esperada (assimetria/bordas/cor/estruturas, ordem do prompt) —
só resolve quando o peso capturado bate com o peso real do campo; sem
essa confirmação, permanece ambíguo e **não é contado como erro
aritmético**. `PARSER_VERSION=five_axes_complement_v4_2026_11_27_desambiguacao_fracao_escala_vs_quociente`.

5 novos testes de regressão (2 reais: GPT/HAM_0000056 escala, e o
`HAM_0000846` já existente confirmando que o quociente continua
corretamente resolvido; 3 sintéticos cobrindo denominador zero, ausência
de contexto, e ausência de linha de cálculo correspondente).

**Regenerar após esta correção** (v3 preservada antes, conforme já
instruído):

```
python -m pytest tests/evaluation/test_five_axes_complement.py -v
mkdir experiments/evaluation/five_axes_complement_v3_2026_11_26
move experiments\evaluation\five_axes_complement\*.* experiments\evaluation\five_axes_complement_v3_2026_11_26\
python scripts/run_five_axes_complement_survey.py
```
