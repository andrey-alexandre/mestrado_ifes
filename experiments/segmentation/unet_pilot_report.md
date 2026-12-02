# Piloto U-Net — ISIC2018 Task1 (Etapa 4, segmentação)

**Isto é um piloto de verificação mecânica, não treino real.** Não seleciona arquitetura, métrica final nem limiar de máscara — essas decisões ficam para discussão posterior. U-Net é o baseline já confirmado. HAM10000 não foi lido nesta execução.

## Resultado geral: TODAS AS VERIFICACOES PASSARAM

| Verificação | Resultado |
|---|---|
| `image_mask_alignment` | PASSOU |
| `weight_update` | PASSOU |
| `checkpoint_save_reload` | PASSOU |
| `predicted_mask_shape` | PASSOU |

## Correspondência imagem↔máscara (reaproveitando o inventário, recomputado por id de zip)

- Imagens: 2594 / Máscaras: 2594 / Pareadas: 2594
- Só em imagens: 0 / Só em máscaras: 0
- Correspondência perfeita: True

- Imagens reais usadas no piloto: 12
- Resolução alvo (imagem e máscara): 256x256
- Origem da U-Net: implementado diretamente em src/segmentation/unet_model.py (Image_Segmentation.code.network nao esta instalado neste ambiente, confirmado por tentativa de import)
- Arquivo de folds: `C:\Projetos\IFES\mestrado_ifes\experiments\segmentation\isic2018_task1_folds.json`
- Agrupamento por lesão disponível: False
- ISIC2018 Task1 nao tem nenhum arquivo de metadados com lesion_id (confirmado por inspecao direta dos dois zips e do diretorio ao lado deles) -- os folds usam um grupo por imagem, nao por lesao.
- HAM10000 tocado nesta execução: False
