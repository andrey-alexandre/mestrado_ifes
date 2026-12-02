# Verificação do Manifesto de Amostra — HAM10000

**Isto é verificação, não congelamento.** Este relatório só confirma ou reprova os 4 critérios abaixo contra um `sample_manifest.csv` já gerado por `scripts/run_ham10000_sampling.py`. Não decide nem executa o congelamento da amostra definitiva do protocolo.

- Manifesto verificado: `C:\Projetos\IFES\mestrado_ifes\experiments\sampling\sample_manifest.csv`

## Resultado geral

**TODOS OS 4 CRITÉRIOS PASSARAM**

## 1. Exatamente 3.000 `lesion_id` distintos

- Linhas no manifesto: 3000
- `lesion_id` distintos: 3000 (esperado: 3000)
- Critério atendido: True

## 2. Uma imagem por lesão

- Uma linha por `lesion_id` distinto: True
- `image_id` distintos: 3000 (sem duplicata: True)
- `lesion_id` duplicados: []
- `image_id` duplicados: []

## 3. Cotas por categoria reproduzíveis

Cotas recomputadas da população real de metadados (mesma lógica/funções da amostragem original: `check_lesion_population` -> `build_lesion_table` -> (exclusões, se houver) -> `compute_quotas_largest_remainder`), comparadas contra a contagem real por `dx` no manifesto.

- Checagem de integridade da população (`lesion_id`/`dx`) ok: True

| Categoria | Cota esperada | Contagem real no manifesto |
|---|---|---|
| `akiec` | 92 | 92 |
| `bcc` | 131 | 131 |
| `bkl` | 292 | 292 |
| `df` | 29 | 29 |
| `mel` | 247 | 247 |
| `nv` | 2170 | 2170 |
| `vasc` | 39 | 39 |

- Divergências encontradas: nenhuma
- Critério atendido: True

## 4. Correspondência de máscara para a condição S1

- Imagens verificadas: 3000
- Com máscara correspondente: 3000
- Sem máscara (faltando): 0
- `image_id` sem máscara: []
- Critério atendido: True

## Aviso

Este script verifica um manifesto já gerado; não altera o manifesto, não decide exclusão, e não congela a amostra definitiva do protocolo.
