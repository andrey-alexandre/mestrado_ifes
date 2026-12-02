# Amostragem HAM10000 — execução (NÃO congela a amostra definitiva)

Execução de preparação/teste da infraestrutura de amostragem (Tarefa 12). **Esta execução não congela a amostra definitiva do protocolo** — o congelamento definitivo depende do fechamento de exclusões aprovadas, decisão fora do escopo desta tarefa.

- Metadados: `D:/Andrey/Mestrado/dataverse_files/HAM10000_metadata`
- Alvo (`--target-n`): 3000
- Semente (`--seed`): 20261106

## 1. Checagem de integridade da população (lesion_id x dx)

- `missing_lesion_id_rows`: 0
- `conflicting_lesion_id_to_dx`: 0
- `unexpected_dx_values`: []
- `ok`: True

## 2. Exclusões aplicadas antes da amostragem

Nenhum arquivo de exclusões foi informado (`--exclusions-file` não usado). Nenhuma exclusão aprovada existe hoje (Tarefa 11 encerrada sem confirmar nenhuma duplicata).

## 3. População elegível por categoria (após exclusões, se houver)

Total elegível: **7470**

| Categoria | Lesões elegíveis |
|---|---|
| `akiec` | 228 |
| `bcc` | 327 |
| `bkl` | 727 |
| `df` | 73 |
| `mel` | 614 |
| `nv` | 5403 |
| `vasc` | 98 |

## 4. Cotas por categoria — método dos maiores restos (Hamilton)

Cota exata = `lesões_da_categoria / total_elegível * alvo`. Parte inteira = piso da cota exata. As `n_extra_units_distribuidas` unidades restantes (alvo menos a soma das partes inteiras) vão, uma a uma, às categorias de maior resto (parte fracionária), em ordem decrescente (empate: ordem alfabética da categoria).

Unidades extras distribuídas: 4

| Categoria | Elegíveis | Cota exata | Parte inteira | Resto | Unidade extra | Cota final |
|---|---|---|---|---|---|---|
| `akiec` | 228 | 91.5663 | 91 | 0.5663 | sim | 92 |
| `bcc` | 327 | 131.3253 | 131 | 0.3253 | não | 131 |
| `bkl` | 727 | 291.9679 | 291 | 0.9679 | sim | 292 |
| `df` | 73 | 29.3173 | 29 | 0.3173 | não | 29 |
| `mel` | 614 | 246.5863 | 246 | 0.5863 | sim | 247 |
| `nv` | 5403 | 2169.8795 | 2169 | 0.8795 | sim | 2170 |
| `vasc` | 98 | 39.3574 | 39 | 0.3574 | não | 39 |

Soma das cotas finais: 3000 (deve ser igual ao alvo 3000).

## 5. Resultado da amostragem

- Lesões sorteadas (uma imagem cada): 3000
- Alvo binário derivado (`binary_target`): `melanoma` se `dx == 'mel'`, `nao_melanoma` para qualquer outro `dx` -- não é sinônimo de benigno/maligno.

## Aviso

Esta execução é de preparação/teste da infraestrutura, não o congelamento da amostra definitiva do protocolo experimental.
