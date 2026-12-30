# Números essenciais para resumo/abstract/conclusão — enquadramento de triagem

Fonte: `numeros_resumo_conclusao.json` (mesmos números, estruturados).
Todos os valores são reais, calculados em 2026-12-29. Frases abaixo são
rascunho de apoio, não texto final — ajustar registro/tom para o corpo
da dissertação.

## Composição da amostra

A amostra principal reúne 3.000 lesões do HAM10000 (247 melanomas,
2.753 não-melanomas, estratificadas em 7 categorias `dx`). Uma amostra
complementar de 300 lesões (Qwen3-VL/MedGemma) não foi reanalisada sob
o enquadramento de triagem nesta entrega.

## Cobertura operacional (indeterminado já incluído)

A cobertura operacional (decisões positiva, negativa ou indeterminada
explícita, qualquer uma delas encaminhável a uma decisão de triagem) é
alta em todas as configurações: 98,4%–100% conforme o sistema/condição
(Gemini 99,8%–100%; GPT 98,4%–98,5%; CNN 100%). Isso contrasta com a
cobertura BINÁRIA diagnóstica antiga, bem mais baixa para alguns
sistemas (ex.: GPT multiagente S2 tinha ~24,7% de cobertura binária)
— a diferença entre as duas leituras não deve ser confundida: a
triagem absorve o indeterminado como decisão operacional válida
(encaminhar), a antiga leitura binária o descartava do denominador.

## Desempenho de triagem e contraste principal

Comparando cada VLM multiagente (condição S2, contorno da máscara
predita) com a CNN em cobertura operacional equivalente (mesmo número
de casos, selecionados pela CNN por maior confiança/distância ao
limiar): o F1 de triagem do Gemini foi 0,241 (IC95% 0,223–0,258) contra
0,389 (IC95% 0,346–0,432) da CNN na mesma cobertura — diferença de
−0,148 (IC95% −0,189 a −0,107; limite inferior unilateral de 95% =
−0,183). O GPT teve desempenho de triagem ainda menor, F1 0,175 (IC95%
0,169–0,181) contra 0,395 (IC95% 0,351–0,437) da CNN — diferença de
−0,220 (IC95% −0,262 a −0,176; limite unilateral = −0,255). Em nenhum
dos dois pares há evidência de superioridade do VLM sobre a CNN na
tarefa de triagem; ao contrário, a CNN seletiva supera ambos os VLMs
com folga substancial.

## Efeito da configuração multiagente e do contorno

A configuração multiagente superou a chamada direta ao VLM na triagem,
para os dois modelos: Gemini +0,089 de F1 (IC95% 0,076–0,102); GPT
+0,014 (IC95% 0,003–0,024). O contorno vermelho (S1/S2) não mostrou
melhora sobre a imagem original (S0) em nenhum dos quatro contrastes
(Gemini S1−S0 −0,010, S2−S0 −0,013; GPT S1−S0 −0,016, S2−S0 −0,013) —
os intervalos do GPT excluem zero do lado negativo (evidência de leve
piora); os do Gemini incluem zero (inconclusivo).

## ROC/AUC da CNN

A AUC global da CNN nas 3.000 lesões elegíveis é 0,794. No domínio
operacional compatível com cada VLM, a CNN mantém sensibilidade maior
à especificidade aproximadamente igualada: 80,6% vs. 74,1% do Gemini
(FPR≈40%); 97,1% vs. 95,1% do GPT (FPR≈80%) — consistente com a
superioridade da CNN observada no contraste principal.

## Disponibilidade de informação de cor nos pareceres (C15)

O campo "cor" do protocolo ABCD foi extraído com sucesso em 98,7%–100%
dos pareceres, em todas as três condições (S0, S1, S2) para os dois
modelos — inclusive em S0, onde não há contorno real sobreposto à
imagem. Isso confirma que os modelos relatam informação de cor
independentemente da presença de um contorno artificial, consistente
com a instrução idêntica entre as três condições.

## Repetibilidade (C25)

A amostra de repetibilidade (100 lesões: 50 melanomas + 50
não-melanomas, distribuídos pelo método de Hamilton entre as seis
categorias `dx` não-melanoma) foi sorteada e está pronta. Nenhuma
chamada de API foi feita — não há, portanto, nenhuma métrica de
concordância ou estabilidade a reportar nesta entrega; a execução
depende de autorização e orçamento ainda pendentes (ver
`c25_repetibilidade/PLANO_EXECUCAO_C25.md`).

## Pendências que não devem ser apresentadas como resolvidas

- C19 permanece em espera.
- Amostra de 300 (análise descritiva complementar) não recalculada sob
  triagem.
- Diferença de cobertura OPERACIONAL com IC bootstrap (análoga à antiga
  tabela de diferenças de cobertura binária) ainda não construída.
