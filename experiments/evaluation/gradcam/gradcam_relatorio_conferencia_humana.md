# Relatório de conferência humana — Grad-CAM (CNN EfficientNetV2-S, classe-alvo melanoma)

**Revisor humano:** stefani. **Data da conferência:** 22/11/2026 (registrada na ficha como `22/11/26`).
**Amostra:** 40 casos fixos, seed 42, 10 TP + 10 TN + 10 FP + 10 FN — mesma amostra já inspecionada por IA. Nenhum mapa novo foi gerado; a amostra não foi ampliada.

**Natureza da conferência:** leitura visual exploratória e independente (não adjudicada) sobre a mesma galeria comparativa (imagem original / input pré-processado da CNN / overlay Grad-CAM). Por decisão do pesquisador, as divergências entre a leitura da IA e a leitura humana são registradas como achado em si — **não houve adjudicação** de qual leitura "está certa"; ambas as fichas (`gradcam_review_template.csv` e `gradcam_review_template_HUMANO.csv`) permanecem preservadas, sem sobrescrita.

**Aviso de alcance:** classificação exploratória (localização aparente da ativação, distribuição visual, coincidência espacial com artefatos visíveis). Não comprova raciocínio clínico, causalidade ou correção diagnóstica do modelo. Classe-alvo do mapa é sempre melanoma, inclusive nas linhas TN/FN. Normalização min-max por imagem — não comparar magnitude absoluta entre casos.

---

## Resultado agregado

| Grupo | Concordância total (4/4 campos) | Discordância em ≥1 campo |
|---|---|---|
| TP | 3/10 | 7/10 |
| TN | 1/10 | 9/10 |
| FP | 6/10 | 4/10 |
| FN | 4/10 | 6/10 |
| **Total** | **14/40 (35%)** | **26/40 (65%)** |

Por campo, nas 40 linhas:

| Campo | Discordâncias |
|---|---|
| `localizacao_ativacao` | 16/40 |
| `coincidencia_artefato_visivel` | 11/40 |
| `mapa_tipo` | 6/40 |
| `possibilidade_avaliacao` | 1/40 |

Este índice de discordância (65% dos casos com pelo menos 1 campo divergente) é substancialmente mais alto do que o observado na conferência humana das 40 sínteses dos VLMs (0 discordâncias) e **não deve ser apresentado como equivalente**. Ele sugere que, para leitura visual de mapas de ativação, a concordância entre a primeira leitura assistida por IA e a leitura humana independente é baixa — especialmente no campo de localização da ativação e na identificação de coincidência com artefatos visíveis.

## Resultado por grupo, com exemplos

### TP (verdadeiro positivo) — 3/10 concordância total
- **HAM_0000876** (um dos dois casos já corrigidos nesta frente): concordância total nos 4 campos (`borda`). IA: *"foco quente logo abaixo/borda da lesão escura... o efeito tipo arco-íris visto no overlay é o próprio colormap"*. Humano: *"foco sobrepondo a borda inferior da estrutura pigmentada em formato de vírgula, estendendo-se para a pele abaixo"*. Leituras convergentes mesmo descritas com palavras diferentes.
- **HAM_0001607** (o outro caso já corrigido): **divergência nova e intencional** (confirmada pelo pesquisador, não erro de preenchimento). IA (já corrigida): `localizacao_ativacao=lesao` — foco principal sobre mancha acastanhada da própria lesão. Humano: `localizacao_ativacao=multiplas_regioes` — *"halo discreto sobre pequeno ponto pigmentado à esquerda e foco intenso separado à direita, sobre área sem pigmentação evidente"*. Registrado como achado, sem adjudicação.

### TN (verdadeiro negativo) — 1/10 concordância total, maior taxa de discordância do conjunto
- **HAM_0001414**: concordam em localização (`regiao_externa`) mas divergem em `coincidencia_artefato_visivel` (IA=`nao`, humano=`sim`). Humano: *"foco dominante no canto superior direito, fora da mancha pigmentada difusa central; fios de pelo cruzam diretamente o foco quente"*. Mesma região apontada, leitura diferente sobre presença de artefato.

### FP (falso positivo) — 6/10 concordância total, maior concordância do conjunto
- **HAM_0000562**: ambos concordam em artefato visível (fio de pelo) e tipo de mapa, mas divergem em localização — IA: `regiao_externa`; Humano: `sem_lesao_identificavel` (*"não há lesão pigmentada bem delimitada neste recorte"*). Distinção sutil entre "fora da lesão" e "lesão não identificável neste recorte".

### FN (falso negativo) — 4/10 concordância total
- **HAM_0000706**: IA aponta ativação `regiao_externa`, "fora da lesão, perto de pequenas estruturas pigmentadas isoladas"; humano aponta `borda`, "transição inferior-direita da lesão; o corpo da lesão (padrão reticular) permanece frio". Leituras próximas espacialmente mas categorizadas em classes vizinhas diferentes (borda vs. região externa) — ilustra o limite de precisão das categorias discretas da ficha para descrever um fenômeno espacial contínuo.

## Limitações desta conferência

- Leitura humana única (um revisor), sem segunda leitura humana cega para medir concordância inter-humana — não é possível separar quanto da discordância IA-vs-humano se deve a erro de uma das partes versus ambiguidade inerente das categorias/imagens.
- Categorias discretas (`lesao`/`borda`/`regiao_externa`/...) frequentemente não capturam bem fenômenos espaciais de fronteira (ver exemplo FN acima) — risco de discordância "de categorização", não de percepção visual.
- Análise exploratória; não estima taxa de acerto do Grad-CAM nem do modelo, apenas descreve onde duas leituras independentes concordam ou não.

---

### Arquivos desta entrega
- `gradcam_review_template.csv` — ficha IA (inalterada).
- `gradcam_review_template_HUMANO.csv` — ficha humana preenchida (stefani, 22/11/2026).
- `gradcam_comparacao_ia_vs_humano.csv` — comparação campo a campo das 40 linhas.
- `gradcam_gallery_comparativa.html` — galeria lado a lado usada na conferência.
- `gradcam_relatorio_conferencia_humana.md` — este relatório.
