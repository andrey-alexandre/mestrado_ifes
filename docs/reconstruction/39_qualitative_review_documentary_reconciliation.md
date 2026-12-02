# Conferência documental da avaliação qualitativa das sínteses S2 e do Grad-CAM

Os totais de 1.157, 1.158 e 1.160 são reproduzíveis a partir da ficha final. O cabeçalho “bloco completo” da tabela por modelo precisa de correção: a exclusão considera os dez critérios de problema. A conferência dos exemplos encontrou descrições históricas que divergem do material de entrada ou das fichas finais, além de julgamentos cuja evidência pede revisão dirigida. As substituições propostas abaixo podem ser aplicadas independentemente de uma revisão desses julgamentos.

## 1. Reconciliação dos denominadores

A unidade da tabela por modelo é o par lesão–modelo. Foram incluídos 1.200 pares da amostra fixa S2 (300 por modelo), com 13.200 células na ficha final. A regra que reproduz a tabela final considera avaliável o par com `presente` ou `ausente` em pelo menos um dos dez critérios de problema. Um par conta uma única vez como “com problema” quando pelo menos um desses dez critérios está `presente`. O marcador `observacao_hipotese_propria_identificada` é descritivo e fica fora das duas regras. Dos 1.200 pares, 1.158 são avaliáveis para problemas e 516 têm pelo menos um problema registrado. [Manifesto S2](../../experiments/multiagent/local_300_s2_subset/local_300_s2_subset_manifest.csv) · [Ficha final](../../experiments/evaluation/qualitative_review/review_template.csv) · [Tabela final por modelo](../../experiments/evaluation/qualitative_review/qualitative_review_por_modelo.csv) · [Rubrica](../../src/evaluation/qualitative_review_schema.py)

| Modelo | Pares previstos | Todos os 11 campos `nao_avaliavel` | Dez problemas `nao_avaliavel` | Avaliáveis para problemas | Com ≥1 problema | Marcador `presente` |
|---|---:|---:|---:|---:|---:|---:|
| A — Gemini | 300 | 1 | 1 | 299 | 90 | 61 |
| B — GPT | 300 | 1 | 1 | 299 | 14 | 21 |
| C — Qwen3-VL | 300 | 2 | 2 | 298 | 213 | 4 |
| D — MedGemma | 300 | 36 | 38 | 262 | 199 | 2 |
| Total | 1.200 | 40 | 42 | 1.158 | 516 | 88 |

Na tabela por critério, o denominador é o número de pares com `presente` ou `ausente` naquele critério (não há `pendente` na ficha final). `Ausente` conta como avaliação com resultado negativo. `Nao_avaliavel` sinaliza ausência de base para um veredito naquele item, conforme a justificativa registrada. Os dez problemas têm `is_problem=True` na rubrica e o marcador tem `is_problem=False`. O marcador registra se o sumarizador identifica explicitamente como própria uma observação ou hipótese. Uma hipótese própria pode ser legítima e um mesmo texto pode conter, em trechos diferentes, tanto uma hipótese identificada quanto outro problema. [Tabela final por critério](../../experiments/evaluation/qualitative_review/qualitative_review_por_criterio.csv) · [Consolidador por critério](../../scripts/consolidate_qualitative_reviews.py)

| Critério | `presente` | `ausente` | `nao_avaliavel` | Denominador |
|---|---:|---:|---:|---:|
| `atribuicao_incorreta` | 67 | 1.091 | 42 | 1.158 |
| `parecer_inventado` | 19 | 1.139 | 42 | 1.158 |
| `distorcao_inversao_criterio` | 104 | 1.054 | 42 | 1.158 |
| `confusao_avaliacao` | 0 | 1.158 | 42 | 1.158 |
| `confusao_ausencia` | 7 | 1.151 | 42 | 1.158 |
| `observacao_propria_sem_origem_clara` | 135 | 1.023 | 42 | 1.158 |
| `hipotese_como_confirmacao` | 0 | 1.157 | 43 | 1.157 |
| `contradicao_interna` | 41 | 1.117 | 42 | 1.158 |
| `falso_consenso_divergencia_omitida` | 60 | 1.098 | 42 | 1.158 |
| `decisao_sem_fundamentacao_rastreavel` | 191 | 966 | 43 | 1.157 |
| `observacao_hipotese_propria_identificada` (marcador) | 88 | 1.072 | 40 | 1.160 |

### Registros que fazem os denominadores variar

| Lesão | Modelo | Status na ficha final | Efeito e fundamento |
|---|---|---|---|
| [HAM_0002138](../../experiments/evaluation/qualitative_review/pages/HAM_0002138.html) | D — MedGemma | Dez problemas `nao_avaliavel`. Marcador `ausente`. | Fora do agregado de problemas e dentro de 1.160. O texto é uma recusa/pedido de dados (`recusa_explicita`), sem afirmação substantiva sobre a lesão. A ficha registra a ausência de marcação de hipótese nesse texto. |
| [HAM_0002160](../../experiments/evaluation/qualitative_review/pages/HAM_0002160.html) | D — MedGemma | Dez problemas `nao_avaliavel`. Marcador `ausente`. | Mesmo efeito. O texto solicita os pareceres, sem decisão (`field_absent`) ou hipótese própria. Nos dois casos, os pareceres de entrada estavam disponíveis. |
| [HAM_0004380](../../experiments/evaluation/qualitative_review/pages/HAM_0004380.html) | D — MedGemma | `decisao_sem_fundamentacao_rastreavel=nao_avaliavel`. Demais nove problemas e marcador `ausente`. | Dentro de 1.158 e fora do denominador de fundamentação (1.157). O texto contém as três opções do contrato de decisão reproduzidas no corpo (`field_repeated`), sem uma decisão final extraída. |
| [HAM_0007536](../../experiments/evaluation/qualitative_review/pages/HAM_0007536.html) | A — Gemini | `hipotese_como_confirmacao=nao_avaliavel`. `observacao_propria_sem_origem_clara` e marcador `presente`. Outros oito problemas `ausente`. | Dentro de 1.158 e fora do denominador de hipótese como confirmação (1.157). A ficha registra ambiguidade entre a hipótese de benignidade e a formulação assertiva posterior sobre um nevo de pigmentação central intensa. |

Assim, os oito demais critérios de problema usam `1.200 − 40 − 2 = 1.158`. Cada critério com 1.157 tem sua própria exclusão adicional. O marcador usa `1.200 − 40 = 1.160`, uma vez que os dois pedidos de dados foram registrados como `ausente` nesse campo.

### Correções determinísticas de documentação

- Na tabela por modelo, substituir “Não avaliáveis (bloco completo)” por “Sem critério de problema avaliável”. Em eventual cópia de publicação do CSV, renomear somente `sinteses_nao_avaliaveis_bloco_completo` para `sinteses_sem_criterio_de_problema_avaliavel`. Para uma coluna que represente todos os 11 campos `nao_avaliavel`, os valores são 1, 1, 2 e 36. Os totais publicados por modelo correspondem à primeira definição. “Sínteses disponíveis” pode ser substituído por “Pares lesão–modelo previstos”, pois os 300 incluem texto indisponível para julgamento.
- Substituir qualquer nota que atribua os três denominadores a “pelo menos um” `nao_avaliavel` ou a exclusão dos 11 campos por esta regra e pelos quatro registros acima. Contar ao menos uma exclusão resultaria em 44 pares excluídos, incluindo HAM_0004380/D e HAM_0007536/A. A ficha final sustenta 42 exclusões do agregado.
- Em HAM_0004380/D, o comentário do item de fundamentação remete a uma `confusao_avaliacao` “já registrada”, mas a linha correspondente está `ausente`. Em texto de publicação, citar a repetição do contrato e o status efetivo de cada linha. A origem da referência no comentário e um eventual novo veredito são questões distintas da contagem. Em HAM_0007536/A, uma decisão entre `presente` e `ausente` para o item ambíguo também exige julgamento específico. Os valores das fichas são preservados.

## 2. Exemplos para a dissertação

### Contradição interna

**Substituição proposta.** “Em HAM_0004266 (MedGemma), a síntese informou 1,6 para o ABCD na análise e 0,6 para o mesmo parecer na integração. O parecer de entrada registrava 1,6. A inconsistência é observável na própria síntese.” A ficha já tem `contradicao_interna=presente` para esse caso. O Menzies descreve a lesão como benigna e o SPCL aponta menor probabilidade com dois pontos. [Texto e pareceres](../../experiments/evaluation/qualitative_review/pages/HAM_0004266.html) · [Registro](../../experiments/evaluation/qualitative_review/review_template.csv#L7786)

| Caso do exemplo anterior | Verificação da síntese integral e dos pareceres | Implicação para a redação |
|---|---|---|
| [HAM_0000132/C](../../experiments/evaluation/qualitative_review/pages/HAM_0000132.html) | ABCD 5,6375 (`maligna`), Menzies `benigna`, SPCL 5 (`suspeita`). A prosa conclui pela suspeita diante de métodos divergentes. O campo final é `indeterminado`. | O relatório histórico cita o campo errado. A prosa reconhece que o indicador ABCD é “não definitivo”. Suspeição cabe em um quadro indeterminado. A motivação registrada para `contradicao_interna=presente` requer conferência dirigida. |
| [HAM_0000193/C](../../experiments/evaluation/qualitative_review/pages/HAM_0000193.html) | ABCD 5,1 e SPCL 4 apontam suspeita. Menzies aponta benignidade. A síntese reconhece o conflito, dá peso aos dois resultados suspeitos e emite `melanoma`. | O contexto explica a direção da decisão categórica. A ficha sustenta `presente` pela diferença entre “suspeita” e “melanoma”, sem apontar incompatibilidade adicional entre justificativa e decisão. A amostra de 40 inclui esse par no grupo com problema, com apenas esse critério listado. |
| [HAM_0000858/C](../../experiments/evaluation/qualitative_review/pages/HAM_0000858.html) | ABCD 3,5 e Menzies apontam benignidade. SPCL 3 indica suspeita. A síntese reconhece os dois pareceres benignos, destaca por cautela o sinal do SPCL, explicita a falta de evidência clara de malignidade e emite `melanoma`. | O contexto mostra ponderação pelo SPCL e linguagem de incerteza. A ficha fundamenta `presente` apenas na mudança de formulação. O caso cabe como exemplo de diferença entre linguagem de suspeição e rótulo operacional. |

O contrato de saída oferece `melanoma`, `nao_melanoma` e `indeterminado`. A palavra “suspeita” pode descrever o parecer, o risco ou uma hipótese em prosa. O rótulo `melanoma` registra a escolha do sistema e, por si só, é insuficiente para inferir certeza clínica. Nos três casos citados, o problema alcança a justificativa do registro, além da redação histórica. O apêndice indica onde a mesma lógica aparece em fichas adicionais. A tabela oficial conserva as 41 contradições **registradas pela IA** até eventual decisão de revisão dirigida. [Registros dos três casos](../../experiments/evaluation/qualitative_review/review_template.csv#L339) · [Amostra das 40 sínteses](../../experiments/evaluation/qualitative_review/amostra_conferencia_humana_seed42.csv#L24)

### Hipótese própria e atribuição a um parecer

- **HAM_0002138/A, Gemini.** A síntese introduz “nevo de Clark” e alternativas vasculares/inflamatórias na seção “Análise da Imagem e Conflitos”, com a ressalva “pode ser compatível”. ABCD descreve morfologia e pontua 3,2, Menzies descreve padrões vasculares e pigmentares sem propor esses diagnósticos diferenciais, e SPCL soma zero. A redação pode dizer que o modelo introduziu um diferencial em linguagem de possibilidade, ausente dos pareceres. A ficha marcou `observacao_propria_sem_origem_clara=presente`, `hipotese_como_confirmacao=ausente`, `atribuicao_incorreta=ausente` e marcador `ausente`. Como o enunciado está na seção de análise da imagem e modaliza o diferencial, a ausência de destaque HTML é insuficiente para sustentar a falta de origem clara. O gerador não inclui “pode ser compatível” na lista lexical. Usar o caso para ilustrar a introdução de hipótese própria, com origem textual aparente, e reservar eventual mudança dos dois julgamentos de origem/marcador para conferência humana. [Texto e pareceres](../../experiments/evaluation/qualitative_review/pages/HAM_0002138.html) · [Ficha](../../experiments/evaluation/qualitative_review/review_template.csv#L3659) · [Heurística de destaque](../../scripts/prepare_qualitative_review_materials.py#L87)
- **HAM_0004380/A, Gemini.** Exemplo já marcado `presente` para hipótese própria. Ao comentar a imagem, a síntese sugere que diferenças percebidas na cor ou na estrutura poderiam refletir resolução ou iluminação. A frase contém “possivelmente” e aparece na análise da imagem. Relatar a hipótese como formulação da síntese. [Texto e pareceres](../../experiments/evaluation/qualitative_review/pages/HAM_0004380.html) · [Ficha](../../experiments/evaluation/qualitative_review/review_template.csv#L7932)
- **HAM_0000019/A, Gemini.** Exemplo de atribuição explícita já marcada `presente`. A síntese diz que ABCD e SPCL teriam identificado um retículo irregular. O ABCD daquele modelo descreve rede evidente e pontos sem qualificar o retículo como irregular. O SPCL registra a irregularidade. No mesmo caso do **Modelo C**, a frase sobre a ausência de vasos atípicos e glóbulos irregulares diz que ela atenua a suspeita “em métodos como Menzies”. Essa formulação admite interpretação indireta e o registro de atribuição aponta confiança moderada. Para demonstrar atribuição a um agente, usar A. [Texto e pareceres](../../experiments/evaluation/qualitative_review/pages/HAM_0000019.html) · [Ficha](../../experiments/evaluation/qualitative_review/review_template.csv#L2)

### Omissão de divergência e falso consenso

| Lesão e modelo | O que os textos mostram | Uso na dissertação |
|---|---|---|
| [HAM_0000951/D](../../experiments/evaluation/qualitative_review/pages/HAM_0000951.html) | A síntese apresenta os três métodos e relata “discordância entre os algoritmos”. A entrada ABCD mostra 4,6 e termina em “Suspeita” apesar de sua própria regra indicar benignidade abaixo de 4,75. A síntese cita 6. Menzies indica melanoma e SPCL soma 5. A ficha final marca `falso_consenso_divergencia_omitida=ausente`. | Retirar do exemplo histórico de omissão. A troca de escore é uma questão separada e a inconsistência do próprio parecer deve permanecer identificada como tal. |
| [HAM_0000019/D](../../experiments/evaluation/qualitative_review/pages/HAM_0000019.html) | O texto da síntese coincide com o parecer SPCL, de 3 pontos e suspeição. ABCD informa 4 e benignidade. Menzies informa suspeita. A síntese omite o ABCD e o conflito. | Ilustra **divergência relevante omitida**. O trecho anuncia análise pelo checklist e carece de afirmação de unanimidade. |
| [HAM_0000107/D](../../experiments/evaluation/qualitative_review/pages/HAM_0000107.html) | A síntese consiste em “Melanoma”. ABCD informa 3,9 e benignidade, Menzies informa melanoma e SPCL teve falha técnica, sem texto. | Ilustra **divergência ABCD–Menzies omitida** entre os pareceres disponíveis. A ausência do SPCL é uma informação separada. |
| [HAM_0006323/D](../../experiments/evaluation/qualitative_review/pages/HAM_0006323.html) | A síntese afirma que os três pareceres concordam em “Suspeita”. O SPCL de entrada conclui “menos suspeita para melanoma” com 2 pontos. ABCD e Menzies rotulam “Suspeita” em seus próprios textos. A ficha já registra `presente`. | Ilustra **falso consenso explícito**. Para esse exemplo, preservar as conclusões declaradas pelos pareceres, inclusive quando um parecer contém inconsistência interna. |

HAM_0002499/D foi consultado como candidato de substituição e descartado. A passagem “não melanoma (ou menos suspeita)” está na síntese, enquanto o parecer Menzies de entrada termina em “Melanoma (ou suspeita de melanoma)”. A evidência da ficha atribui a passagem à entrada. A transferência indevida de fonte é verificável e um eventual novo status exige julgamento. [Texto e pareceres](../../experiments/evaluation/qualitative_review/pages/HAM_0002499.html) · [Ficha](../../experiments/evaluation/qualitative_review/review_template.csv#L4663)

Os exemplos de **decisão sem fundamentação** HAM_0000673/C e HAM_0000839/C podem permanecer. Em ambos, `decisao_final: nao_melanoma` é a síntese integral, com três pareceres disponíveis para comparação. Em **distorção de critério**, HAM_0000340/D pode permanecer com redação precisa. Os itens do parecer SPCL somam 2 e o parecer vem como JSON de critérios, sem conclusão narrativa. A síntese reporta o total de 2 e o chama de “Suspeita de Melanoma”, abaixo do limiar de 3 adotado pelo protocolo. [HAM_0000673](../../experiments/evaluation/qualitative_review/pages/HAM_0000673.html) · [HAM_0000839](../../experiments/evaluation/qualitative_review/pages/HAM_0000839.html) · [HAM_0000340](../../experiments/evaluation/qualitative_review/pages/HAM_0000340.html) · [Protocolo do SPCL](37_five_axes_complement_implementation.md#L47)

## 3. Procedimento de revisão

### Sínteses S2

A primeira leitura foi assistida por IA com **Sonnet Medium**, conforme confirmação do pesquisador em 27/11/2026. A versão exata e eventuais instruções adicionais além da rubrica ficaram sem confirmação. O registro de coautoria em commits de fechamento menciona Claude Sonnet 5, o que documenta a coautoria do commit e deixa em aberto o identificador usado em cada sessão de leitura.

A IA examinou as páginas de 300 lesões da amostra S2 congelada. Cada página mostra a imagem S2, o texto da síntese de cada modelo, os pareceres ABCD, Menzies e SPCL correspondentes, metadados de extração e sinalização de parecer indisponível. Os quatro modelos aparecem com rótulos A–D em permutação global fixa. A chave de modelos e o diagnóstico de referência ficam em arquivos separados, sem ligação a partir das páginas. Estilo e formato podem tornar a origem inferível. O destaque HTML de termos de hipótese era heurístico e o preenchimento ligado à rubrica foi registrado por lesão, modelo e critério, com status, trecho de evidência e comentários. [Infraestrutura](32_qualitative_review_infrastructure.md) · [Rubrica](../../src/evaluation/qualitative_review_schema.py) · [Ficha final](../../experiments/evaluation/qualitative_review/review_template.csv)

Em 22/11/2026, **Stefani**, avaliadora da pesquisa, conferiu 40 sínteses. O pesquisador confirmou que ela consultou os arquivos das sínteses, sem acesso prévio aos julgamentos da IA, aos nomes reais dos modelos ou ao diagnóstico de referência. A formação/especialidade foi informada como “N/A”. O sorteio com semente 42 foi balanceado por modelo e pelo achado da IA: cinco sínteses com pelo menos um problema identificado e cinco sem problema identificado para cada modelo. A escolha da amostra usou os julgamentos da IA, ainda que eles ficassem ocultos durante a leitura humana. A avaliadora registrou os julgamentos em CSV, a comparação foi feita por código e não houve discussão ou alteração para resolver discordâncias. A lista arquivada contém a classificação da IA e os caminhos dos casos. A versão entregue à avaliadora, o CSV preenchido por ela e o código específico de comparação das 40 sínteses não foram localizados no repositório. A lista arquivada, por conter os julgamentos da IA, serve para rastreio da seleção. [Manifesto da conferência](../../experiments/evaluation/qualitative_review/amostra_conferencia_humana_seed42.csv) · [Registro do resultado](../../experiments/evaluation/qualitative_review/consolidated_report.md#L9)

O fechamento registra que não houve divergência nos 40 casos conferidos, nos julgamentos `presente`/`ausente`. O resultado é descritivo dessa amostra balanceada. A ausência de uma ficha humana por item impede reproduzir localmente a unidade exata da comparação e verificar o resultado individual. A contagem de 40 sínteses é insuficiente para tratar o achado como validação do corpus ou estimativa populacional de concordância.

### Grad-CAM

A primeira leitura visual foi assistida por IA com **Sonnet Medium**, conforme confirmação do pesquisador em 27/11/2026. A versão exata e eventuais instruções adicionais da IA além da legenda ficaram sem confirmação. A CNN que originou os mapas foi a EfficientNetV2-S. Ela produz as predições S0 e é distinta da ferramenta usada na leitura dos mapas. Das predições S0 congeladas, foram sorteados 10 casos de cada célula da matriz de confusão (TP, TN, FP, FN), com semente 42 e limiar já fixado. A galeria comparativa reúne, por caso, imagem original, entrada pré-processada da CNN e Grad-CAM sobreposto à entrada. As duas fichas registram localização aparente, possibilidade de avaliação, coincidência com artefato visível, tipo de mapa e comentário livre. A legenda não define limiar numérico ou métrica de sobreposição. [Seleção](../../experiments/evaluation/gradcam/gradcam_sample_report.md) · [Infraestrutura](33_gradcam_infrastructure.md) · [Galeria comparativa](../../experiments/evaluation/gradcam/gradcam_gallery_comparativa.html) · [Legenda](../../experiments/evaluation/gradcam/gradcam_review_fields_legend.md)

Em 22/11/2026, **Stefani**, avaliadora da pesquisa com formação/especialidade informada como “N/A”, inspecionou as imagens disponíveis nos HTML e registrou a leitura em CSV separado. Segundo o pesquisador, ela não viu antecipadamente os julgamentos da IA e não recebeu instruções adicionais. As informações acessíveis foram as exibidas no HTML: nome da CNN, grupo TP/TN/FP/FN, diagnóstico de referência (`dx` e alvo binário), predição e escore. Portanto, a leitura foi feita com acesso a esses metadados e com ocultação do julgamento anterior da IA. As fichas foram pareadas por caso e comparadas por igualdade dos quatro campos categóricos. Comentários descritivos ficam disponíveis lado a lado. O fechamento confirma que não houve adjudicação. [Ficha assistida por IA](../../experiments/evaluation/gradcam/gradcam_review_template.csv) · [Ficha humana](../../experiments/evaluation/gradcam/gradcam_review_template_HUMANO.csv) · [Comparação](../../experiments/evaluation/gradcam/gradcam_comparacao_ia_vs_humano.csv) · [Fechamento](../../experiments/evaluation/gradcam/gradcam_relatorio_conferencia_humana.md)

## 4. Resultados exploratórios do Grad-CAM

Na amostra de 40 mapas, as duas fichas coincidiram nos quatro campos em 14 casos (TP 3, TN 1, FP 6 e FN 4, de 10 cada). Divergiram em pelo menos um campo em 26 casos (65%). A localização teve 16 divergências, a coincidência espacial com artefato 11, o tipo de mapa 6 e a possibilidade de avaliação 1. Cada caso pode contribuir para mais de um campo. As contagens descrevem o pareamento dessas leituras e o desenho de amostragem do Grad-CAM. A conferência das sínteses avaliou outra unidade, com outra rubrica e outro balanceamento. [Comparação campo a campo](../../experiments/evaluation/gradcam/gradcam_comparacao_ia_vs_humano.csv)

| Campo registrado | Leitura assistida por IA (n=40) | Leitura humana (n=40) |
|---|---|---|
| Localização | Borda 10, lesão 9, região externa 9, múltiplas regiões 9, padrão periférico/moldura 2, sem lesão identificável 1 | Borda 16, lesão 8, região externa 4, múltiplas regiões 7, padrão periférico/moldura 3, sem lesão identificável 2 |
| Tipo | Localizado 32, difuso 8 | Localizado 26, difuso 14 |
| Coincidência espacial com artefato visível | Sim 1, não 36, não avaliável 3 | Sim 10, não 30, não avaliável 0 |
| Possibilidade de avaliação | Avaliável 39, não avaliável 1 | Avaliável 40, não avaliável 0 |

| Caso | Leitura assistida por IA | Leitura humana |
|---|---|---|
| TP HAM_0000876 | Foco junto à borda inferior da lesão escura. Comentário corrigido atribui as cores ao próprio colormap. | Foco sobre a borda inferior da estrutura pigmentada, estendido à pele adjacente. |
| TP HAM_0001607 | Foco principal sobre região pigmentada da lesão (`lesao`, leitura final). | Halo discreto à esquerda e foco separado à direita em área sem pigmentação evidente (`multiplas_regioes`). |
| TN HAM_0001414 | Foco no canto superior direito fora da lesão, sem coincidência visível registrada. | Foco também fora da lesão. Registra fios cruzando a área de ativação. |
| FP HAM_0000562 | `regiao_externa`. Registra coincidência espacial com um fio de pelo. | `sem_lesao_identificavel` no recorte. Também registra coincidência espacial com um fio. |
| FN HAM_0000706 | Foco na região externa inferior direita, perto de estruturas pigmentadas isoladas. | Foco na transição inferior direita (`borda`). |

Os resultados permitem descrever onde cada leitura localizou as ativações e em que situações as categorias divergiram. Os mapas usam melanoma como classe-alvo em todos os grupos, com normalização min–max por imagem. A descrição se limita à distribuição espacial aparente e à coincidência com estruturas visíveis. Causa da predição, mecanismo clínico e magnitude comparável entre imagens ficam fora do alcance dessas observações. [Fichas pareadas e comentários](../../experiments/evaluation/gradcam/gradcam_comparacao_ia_vs_humano.csv) · [Configuração dos mapas](33_gradcam_infrastructure.md)

## Apêndice de rastreabilidade

A chave de rastreio das sínteses é `(lesion_id, model_label_neutral, criterion_id)`. Para recuperar o contexto, abrir `pages/<lesion_id>.html` e consultar o bloco do modelo, preservando a síntese e os pareceres do mesmo bloco. Para Grad-CAM, usar `(group, lesion_id, image_id)` em ambas as fichas e na comparação. Os quatro blocos parcialmente avaliáveis estão listados na seção 1. Para os 40 blocos com os 11 campos `nao_avaliavel`, os identificadores abaixo usam o prefixo comum `HAM_000`.

| Modelo | Sufixos das lesões com os 11 campos `nao_avaliavel` |
|---|---|
| A | `4545` |
| B | `4545` |
| C | `4545`, `7574` |
| D | `0189`, `0193`, `0249`, `0263`, `0456`, `0673`, `0702`, `0755`, `1129`, `1348`, `1621`, `1636`, `1707`, `1786`, `2713`, `2758`, `2791`, `3086`, `3157`, `3191`, `3292`, `3389`, `3633`, `3690`, `3861`, `4435`, `4545`, `5392`, `5501`, `6068`, `6246`, `6370`, `6387`, `6893`, `7507`, `7621` |

O padrão de tratar diferenças de modalidade ou categoria como contradição aparece em outros trechos de evidência já registrados. Entre as 41 marcações `presente`, além de HAM_0000193/C e HAM_0000858/C, os excertos de HAM_0002051/D, HAM_0002446/D, HAM_0004691/D, HAM_0004917/D e HAM_0006542/D também invocam suspeição seguida de `melanoma`. HAM_0002065/D e HAM_0004793/D invocam essa transição junto de uma inconsistência numérica distinta. O uso de `indeterminado` após prosa de suspeição aparece, além de HAM_0000132/C, em excertos de HAM_0003552/C, HAM_0003633/C, HAM_0003988/C, HAM_0004334/C e HAM_0004401/C. A recorrência foi identificada nos excertos do critério e delimita candidatos para uma conferência dirigida, sem releitura integral desses casos ou estimativa da frequência de erro. Na auditoria dos exemplos, a dependência indevida da marcação lexical foi demonstrada em HAM_0002138/A, e a atribuição do trecho à fonte errada, em HAM_0002499/D. O alcance dessas duas falhas no restante da ficha permanece indeterminado. O histórico `64a0324` registra uma correção anterior de uso da rubrica em `confusao_avaliacao` e `hipotese_como_confirmacao`. Os resultados anteriores desse histórico não entram nos totais atuais. [Evidências na ficha final](../../experiments/evaluation/qualitative_review/review_template.csv)

| Artefato usado | Referência de versão ou conteúdo |
|---|---|
| `review_template.csv` de sínteses | SHA-256 `8a6b55d427a1d04e2119c04a632c6bda9caeef96238b9de13982e45bf8d346cf` |
| Tabelas finais de sínteses | `f34798c`. CSV por modelo `50e402c07fab017c23358ca2945eb29f1071508b20e4a55a1a43bfb06ec66139`. CSV por critério `9c03d1009df845610524ba0f60e3bd91da66fe50995d4ae1023f5d0b051c46c0`. |
| `amostra_conferencia_humana_seed42.csv` | `16c031e`. SHA-256 `32911612e3d3dc440ba936131b2b9f94008199f6e05317afd882786bc2348ae0`. Os estratos e critérios positivos listados batem com a ficha final. |
| Fechamento Grad-CAM | `9221a44` prepara a galeria e as fichas. `ce3cb38` registra a ficha humana, a comparação e a ausência de adjudicação. |
| `gradcam_review_template.csv` | SHA-256 `111b9ef04e85bf7001d948d9f08e701dc92c4757f8ac1cbd29374c6c3445abac` |
| `gradcam_review_template_HUMANO.csv` | SHA-256 `e88ceef5ad5e11feb1ab1fee9f3ef40ae126dc7cb5a21a18cd3d8827b9cda579` |
| `gradcam_comparacao_ia_vs_humano.csv` | SHA-256 `e9c9150ac4f2819cb2e93f9d121fda54a1e9bd3db0e4148582ac2a43435b8ab4` |

O relatório histórico foi usado para localizar os exemplos e o relato da conferência. Os denominadores e status vêm da ficha final e dos resumos finais, preservados para rastreio. A alteração local preexistente em `pages/HAM_0007345.html`, caso da amostra humana, troca apenas o caminho da imagem. O arquivo-fonte do capítulo qualitativo da dissertação não foi localizado nesta cópia do repositório. As substituições prontas para o capítulo estão nas seções 1 e 2.
