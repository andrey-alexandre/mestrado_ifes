# 18 — Fechamento real: modelo final congelado e máscaras de S2 geradas

Consolidação de resultados **já executados pelo pesquisador** (Mac/MPS,
2026-11-11/12) — esta sessão só leu os arquivos de saída reais
retornados; nenhum script foi executado aqui
(`feedback_no_autonomous_execution`).

## 1. Épocas e limiar fixados (`run_segmentation_final_config_fit.py`, 2026-11-11)

- `chosen_epochs = 17` — mediana real (round-half-up) dos 5
  `chosen_epochs` das rodadas externas reais para `deeplabv3plus`
  (18, 15, 16, 20, 17), lida diretamente dos 5 arquivos-fonte, não
  recomputada de memória.
- `chosen_threshold = 0.5` — busca out-of-fold (5 treinos novos, 17
  épocas fixas cada, sem early stopping), sem empate
  (`empate=False`, `empate_simetrico=False`). Dice médio pooled no
  limiar escolhido: 0,8683 (pico da tabela: 0,3→0,8545 ... 0,5→0,8683
  ... 0,7→0,8577 — curva suave e unimodal, sem degenerescência).
- Correspondência imagem↔máscara: 2.594/2.594, perfeita. HAM10000 não
  tocado nesta etapa.
- 0 imagens com referência inválida ignoradas em qualquer um dos 5
  folds da busca out-of-fold.

## 2. Modelo final (`run_segmentation_final_retrain.py`)

Confirmado indiretamente pelo resumo de `run_s2_mask_generation.py`
(arquivo `final_model_frozen_config.json`/`.pt` ainda não copiados para
este repositório, mas seu conteúdo é citado e usado pelo passo 3):

- Arquitetura: DeepLabV3+-ResNet34, 17 épocas, treinado do zero em todas
  as 2.594 imagens elegíveis do ISIC2018 Task1.
- **Checkpoint SHA-256: `d15b712895fafac665329d138b03e9de6bd8837676bcc8f4c675042c5d206f31`**
  — identificador real e verificável deste modelo a partir de agora;
  qualquer uso futuro do "segmentador final" deve bater com este hash.
- Limiar congelado junto ao checkpoint: 0,5 (mesmo valor do passo 1).

## 3. Máscaras de S2 geradas (`run_s2_mask_generation.py`, 2026-11-12)

- Manifesto verificado: SHA-256 bateu com o registro congelado
  (`32bbd1b318dccca048abeb25de64e6b1f2db6184d589286606a73271d6392799`,
  `10_frozen_sample_registry.md`) nesta execução.
- **3.000/3.000 casos contabilizados**: OK=3.000, vazias=6, falhas=0.
  Nenhum caso descartado ou substituído; nenhuma máscara de referência
  usada como fallback (confirmado pelo campo
  `reference_mask_used_as_fallback: false` no resultado).
- Tempo total de inferência: 33,7s (3.000 imagens, MPS).
- **As 6 máscaras vazias** (predição sem nenhum pixel positivo acima do
  limiar 0,5), identificadas por `image_id`/`dx`/`binary_target`:

| image_id | dx | binary_target |
|---|---|---|
| ISIC_0030114 | bcc | nao_melanoma |
| ISIC_0025985 | bkl | nao_melanoma |
| ISIC_0024809 | nv | nao_melanoma |
| ISIC_0029792 | nv | nao_melanoma |
| ISIC_0025249 | vasc | nao_melanoma |
| ISIC_0029514 | vasc | nao_melanoma |

Nenhuma das 6 é um caso `binary_target=melanoma` — registrado como fato
observado, não investigado mais a fundo aqui (não é uma pendência
bloqueante: o protocolo já define que uma máscara vazia é um resultado
válido de S2, não uma falha, e não há fallback para a referência).

## 4. Portão da próxima entrega — ABERTO

Conforme definido pelo pesquisador em `17_...md §4`: "o que libera a
próxima entrega é o checkpoint congelado e as 3.000 imagens
contabilizadas na geração de S2." Ambos estão cumpridos com resultado
real, não auto-relatado pelo assistente. A preparação conjunta de
S0/S1/S2 pode começar — ainda sem nenhuma chamada a VLM.

## 5. Pendência administrativa, não bloqueante

`final_model_frozen_config.json`, `final_model_report.md`, o checkpoint
`.pt` (~100+ MB esperado) e a pasta `s2_masks/` (3.000 PNGs) ainda não
foram copiados para este repositório — só os três relatórios/JSON
"leves" (`final_config_fit_*`, `s2_mask_generation_*`) chegaram. Isso
não bloqueia o fechamento desta etapa (o hash do checkpoint e a
contagem de S2 já vieram embutidos no resumo de
`s2_mask_generation_results.json`), mas qualquer tarefa futura que
precise abrir o checkpoint ou uma máscara específica vai exigir copiar
esses arquivos também.
