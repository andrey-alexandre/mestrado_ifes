# Verificação do avaliador estatístico (Etapa 6) — dados simulados

**DADOS SIMULADOS -- NAO E UMA AVALIACAO REAL**

## Sistema simulado: `sistema_a_S0`

### Pareamento
- Lesões ausentes (3): `['HAM_0000001', 'HAM_0000002', 'HAM_0000003']`
- Lesões duplicadas: `{'HAM_0000011': ['/sim/sistema_a_S0/ISIC_0000011.jpg', '/sim/sistema_a_S0/outra_pasta/ISIC_0000011.jpg']}`
- Caminhos órfãos (sem linha no manifesto): `['/sim/sistema_a_S0/ISIC_9999999.jpg']`

### Indicadores
- n_total=60 positivo=20 negativo=34 indeterminado=2 ausente=3 nao_reconhecido=1
- 5 métricas binárias (n_binary=54): accuracy=1.0 precision=1.0 sensitivity=1.0 specificity=1.0 f1=1.0
- Cobertura binária: 0.9
- Taxa de saída válida: 0.9333333333333333
- Acurácia sobre o total: 0.9
- Quebra de indeterminados por classe real: `{'nao_melanoma': {'count': 2, 'total_in_class': 40, 'rate': 0.05}, 'melanoma': {'count': 0, 'total_in_class': 20, 'rate': 0.0}}`

## Sistema simulado: `sistema_b_S1`

### Pareamento
- Lesões ausentes (5): `['HAM_0000021', 'HAM_0000022', 'HAM_0000023', 'HAM_0000024', 'HAM_0000025']`
- Lesões duplicadas: `{'HAM_0000041': ['/sim/sistema_b_S1/ISIC_0000041.jpg', '/sim/sistema_b_S1/outra_pasta/ISIC_0000041.jpg']}`
- Caminhos órfãos (sem linha no manifesto): `[]`

### Indicadores
- n_total=60 positivo=19 negativo=35 indeterminado=1 ausente=5 nao_reconhecido=0
- 5 métricas binárias (n_binary=54): accuracy=1.0 precision=1.0 sensitivity=1.0 specificity=1.0 f1=1.0
- Cobertura binária: 0.9
- Taxa de saída válida: 0.9166666666666666
- Acurácia sobre o total: 0.9
- Quebra de indeterminados por classe real: `{'nao_melanoma': {'count': 0, 'total_in_class': 40, 'rate': 0.0}, 'melanoma': {'count': 1, 'total_in_class': 20, 'rate': 0.05}}`

## Bootstrap estratificado e pareado

- Réplicas de demonstração: 20 (numero de replicas so para demonstracao, NAO e o B final da analise definitiva.)
- Cotas originais por categoria (`dx`): `{'nv': 30, 'mel': 20, 'bkl': 10}`
- Cota preservada em TODAS as réplicas: True
- Mesma réplica reaproveitada entre sistemas: True
- A mesma lista replicas[i] (com repeticoes) foi passada como expected_lesion_ids para TODOS os sistemas em cada replica -- nao houve resorteio independente por sistema. Verificado por construcao do loop acima, nao apenas por inspecao do resultado.

### Amostra das 3 primeiras réplicas

- réplica 0: tamanho=60 cotas={'bkl': 10, 'mel': 20, 'nv': 30} cota_preservada=True por_sistema={'sistema_a_S0': {'accuracy_over_total': 0.9, 'binary_accuracy': 1.0}, 'sistema_b_S1': {'accuracy_over_total': 0.8666666666666667, 'binary_accuracy': 1.0}}
- réplica 1: tamanho=60 cotas={'bkl': 10, 'mel': 20, 'nv': 30} cota_preservada=True por_sistema={'sistema_a_S0': {'accuracy_over_total': 0.9333333333333333, 'binary_accuracy': 1.0}, 'sistema_b_S1': {'accuracy_over_total': 0.9333333333333333, 'binary_accuracy': 1.0}}
- réplica 2: tamanho=60 cotas={'bkl': 10, 'mel': 20, 'nv': 30} cota_preservada=True por_sistema={'sistema_a_S0': {'accuracy_over_total': 0.85, 'binary_accuracy': 1.0}, 'sistema_b_S1': {'accuracy_over_total': 0.9333333333333333, 'binary_accuracy': 1.0}}
