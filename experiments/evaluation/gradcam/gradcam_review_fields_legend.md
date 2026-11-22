# Ficha de revisão visual do Grad-CAM — legenda dos campos

Ficha: `gradcam_review_template.csv` (40 linhas, 10 TP + 10 TN + 10 FP + 10 FN, semente 42 — mesma amostra do doc 33, nenhuma ampliação). Análise qualitativa exploratória — não comprova raciocínio clínico nem causalidade, não é critério de aprovação de modelo.

Classe-alvo do mapa: sempre melanoma (inclusive nas linhas TN/FN — não interpretar baixa ativação como prova do motivo da decisão negativa). Normalização por imagem — não comparar magnitude absoluta entre linhas. `predicted_score` é o **escore predito de melanoma** (saída do classificador antes do limiar), não uma confiança calibrada.

## Colunas já preenchidas (vêm do manifesto/execução, não editar)
`group`, `lesion_id`, `image_id`, `dx`, `true_binary_target`, `predicted_binary_target`, `predicted_score`, `overlay_image_path`, `input_image_path`, `original_image_path` (caminhos relativos a `experiments/evaluation/gradcam/`).

## Colunas para preenchimento (revisor) — três dimensões deliberadamente separadas

- `localizacao_ativacao`: **onde** a ativação se concentra. Um de:
  - `lesao` — sobre a própria mancha/estrutura pigmentada.
  - `borda` — na transição lesão/pele, tocando o contorno da lesão.
  - `regiao_externa` — fora da lesão, sobre pele sem pigmentação aparente.
  - `multiplas_regioes` — mais de um foco separado, em categorias diferentes.
  - `padrao_periferico_moldura` — ativação concentrada nas bordas da própria imagem (moldura), com o centro frio — um padrão espacial observado, **sem atribuição de causa** (não afirmar que é artefato de tiling/padding/pré-processamento sem evidência adicional).
  - `sem_lesao_identificavel` — nenhuma lesão reconhecível neste recorte.
- `possibilidade_avaliacao`: `avaliavel` / `nao_avaliavel` — **independente** da anterior. Uma imagem com padrão periférico é `avaliavel` (dá para descrever a localização, só que ela não é sobre a lesão). Só é `nao_avaliavel` quando não há base visual suficiente para classificar localização alguma (ex.: lesão ausente do recorte).
- `coincidencia_artefato_visivel`: `sim` / `nao` / `nao_avaliavel` — coincidência espacial com um artefato **fisicamente visível na imagem** (pelo, régua, bolha de contato, reflexo/difração) e **só isso** — não cobre hipóteses sobre processamento interno do modelo. Registrar como observação espacial; não implica causalidade.
- `mapa_tipo`: `difuso` / `localizado` / `nao_avaliavel`.
- `comentario`: texto livre, descritivo, sem atribuição causal não sustentada pela imagem.
- `review_mode`: `assistido_por_ia` ou `humano` — nunca deixar implícito.
- `reviewer_id`, `review_date`: identificação e data (AAAA-MM-DD) de quem preencheu/validou a linha. **Vazio = ainda não validado por humano**, mesmo quando `review_mode=assistido_por_ia` já preencheu as demais colunas.

Sem limiar numérico definido para nenhuma destas categorias e sem cálculo de métrica de sobreposição — são descrições visuais exploratórias, registradas como tal.

Linhas sem inspeção efetiva da imagem devem ficar com as colunas de julgamento vazias (pendente), nunca preenchidas por inferência do nome do arquivo/log.
