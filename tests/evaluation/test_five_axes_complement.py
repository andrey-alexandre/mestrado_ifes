"""Exemplos controlados para o complemento dos cinco eixos
(`src.evaluation.five_axes_complement`). Cobre: extração ambígua, pesos
distintos por campo (ABCD/SPCL), arredondamento sensível à precisão
declarada, regra Menzies incompleta, limites exatos do ABCD, e
resolução do contrato oficial do sumarizador sem fallback lexical.
"""
from src.evaluation import five_axes_complement as fx


# ---------------------------------------------------------------------------
# Tokenizador
# ---------------------------------------------------------------------------
def test_tokenize_flat_quoted_fields():
    text = "assimetria='1: motivo A' bordas='4: motivo B' cor='3: motivo C' estruturas='2: motivo D' explicacao='X=4.2'"
    tokens = fx.tokenize_pydantic_repr(text)
    tmap = fx.tokens_by_name(tokens)
    assert tmap["assimetria"].raw_value == "1: motivo A"
    assert tmap["explicacao"].raw_value == "X=4.2"


def test_tokenize_handles_apostrophe_inside_value_via_quote_switch():
    # repr() do Python troca para aspas duplas quando o conteúdo tem aspas simples.
    text = 'assimetria="1: lesao d\'agua" bordas=\'4: motivo\''
    tokens = fx.tokenize_pydantic_repr(text)
    tmap = fx.tokens_by_name(tokens)
    assert tmap["assimetria"].raw_value == "1: lesao d'agua"
    assert tmap["bordas"].raw_value == "4: motivo"


def test_tokenize_nested_menzies_structure():
    text = (
        "positivas=MenziesPositiveAnswer(veu_azul_branco='0. x', multiplos_pontos_marrons='0. x', "
        "pseudopodes='0. x', streaming_radial='0. x', despigmentacao_tipo_cicatriz='0. x', "
        "pontos_pretos_perifericos='0. x', multiplas_cores='0. x') "
        "negativas=MenziesNegativeAnswer(simetria='1. x', cor_unica='0. x') explicacao='sem melanoma'"
    )
    tokens = fx.tokenize_pydantic_repr(text)
    tmap = fx.tokens_by_name(tokens)
    assert tmap["positivas"].kind == "nested"
    inner = fx.tokens_by_name(fx.tokenize_pydantic_repr(tmap["positivas"].raw_value))
    assert inner["veu_azul_branco"].raw_value == "0. x"


def test_tokenize_unexpected_structure_returns_none():
    assert fx.tokenize_pydantic_repr("isto nao e um repr valido {{{") is None


# ---------------------------------------------------------------------------
# Extração numérica / sim-não
# ---------------------------------------------------------------------------
def test_extract_numeric_field_ok():
    tmap = fx.tokens_by_name(fx.tokenize_pydantic_repr("assimetria='1: motivo'"))
    e = fx.extract_numeric_field(tmap, "assimetria", (0, 2))
    assert e.status == "ok" and e.numeric_value == 1.0


def test_extract_numeric_field_sem_numero_inicial_fica_ambiguo():
    tmap = fx.tokens_by_name(fx.tokenize_pydantic_repr("assimetria='sem avaliacao clara'"))
    e = fx.extract_numeric_field(tmap, "assimetria", (0, 2))
    assert e.status == "sem_numero_inicial" and e.numeric_value is None


def test_extract_numeric_field_fora_do_dominio_prompt():
    tmap = fx.tokens_by_name(fx.tokenize_pydantic_repr("bordas='12: motivo'"))
    e = fx.extract_numeric_field(tmap, "bordas", (0, 8))
    assert e.status == "fora_do_dominio_prompt" and e.numeric_value == 12.0


def test_extract_numeric_field_campo_ausente():
    tmap = fx.tokens_by_name(fx.tokenize_pydantic_repr("outra_coisa='x'"))
    e = fx.extract_numeric_field(tmap, "assimetria", (0, 2))
    assert e.status == "campo_ausente"


def test_extract_sim_nao_field_variacoes():
    tmap = fx.tokens_by_name(fx.tokenize_pydantic_repr(
        "padrao_de_pigmentacao_atipico='Sim, presente' veu_azul_branco_irregular='Não, ausente'"
    ))
    sim = fx.extract_sim_nao_field(tmap, "padrao_de_pigmentacao_atipico")
    nao = fx.extract_sim_nao_field(tmap, "veu_azul_branco_irregular")
    assert sim.numeric_value == 1.0 and nao.numeric_value == 0.0


# ---------------------------------------------------------------------------
# ABCD -- aritmética + classificação
# ---------------------------------------------------------------------------
def _abcd_text(a, b, c, d, explicacao):
    return f"assimetria='{a}: x' bordas='{b}: x' cor='{c}: x' estruturas='{d}: x' explicacao='{explicacao}'"


def test_abcd_consistente_1_decimal():
    # (1*1.3)+(4*0.1)+(3*0.5)+(2*0.5) = 1.3+0.4+1.5+1.0 = 4.2
    text = _abcd_text(1, 4, 3, 2, "Calculo: (1*1.3)+(4*0.1)+(3*0.5)+(2*0.5) = 4.2. "
                                   "Como o resultado final (4.2) e inferior a 4.75, a lesao e benigna.")
    r = fx.analyze_abcd_record(text)
    assert r.recomputed_score == 4.2
    assert r.declared_score == 4.2
    assert r.declared_score_precision_decimals == 1
    assert r.score_comparison_status == "consistente"
    assert r.derived_classification == "benigna"
    assert r.declared_classification_text == "benigna"


def test_abcd_arredondamento_respeita_precisao_declarada():
    # soma real = 4.25 (1.3*1 + 0.1*5 + 0.5*3 + 0.5*2 = 1.3+0.5+1.5+1.0=4.3 -- usar outro exemplo)
    # 1*1.3 + 0*0.1 + 3*0.5 + 3*0.5 = 1.3+0+1.5+1.5 = 4.3 -- declarado com 0 casas: "4"
    text = _abcd_text(1, 0, 3, 3, "Soma = 4.3. Resultado final (4) e inferior a 4.75, lesao benigna.")
    r = fx.analyze_abcd_record(text)
    assert r.recomputed_score == 4.3
    # declarado com 0 casas decimais -> compara 4.3 arredondado a 0 casas (4) vs declarado (4)
    assert r.declared_score_precision_decimals == 0
    assert r.score_comparison_status == "consistente"


def test_abcd_inconsistencia_aritmetica_real():
    # soma real = 4.2, mas o modelo declara 5.0 (viola a propria conta)
    text = _abcd_text(1, 4, 3, 2, "Resultado final (5.0) e superior a 4.75, lesao suspeita.")
    r = fx.analyze_abcd_record(text)
    assert r.recomputed_score == 4.2
    assert r.declared_score == 5.0
    assert r.score_comparison_status == "inconsistencia_aritmetica"


def test_abcd_componente_fora_do_dominio_prompt():
    text = _abcd_text(1, 9, 3, 2, "Resultado final (4.6) e inferior a 4.75.")
    r = fx.analyze_abcd_record(text)
    assert r.extractions["bordas"].status == "fora_do_dominio_prompt"
    assert any("bordas_fora_do_dominio_prompt" in f for f in r.arithmetic_findings)


def test_abcd_componente_sem_numero_fica_nao_avaliavel_nao_erro():
    text = _abcd_text(1, "indefinido", 3, 2, "sem conclusao numerica clara")
    r = fx.analyze_abcd_record(text)
    assert r.recomputed_score is None
    assert r.score_comparison_status == "nao_avaliavel_componentes_insuficientes"


def test_abcd_escore_final_ambiguo_fica_nao_avaliavel():
    # Nenhuma frase-ancora ("resultado final"/"pontuacao final"/"soma ponderada")
    # e nenhum "=" no texto -- nada para extrair como escore final declarado.
    text = _abcd_text(1, 4, 3, 2, "Descricao qualitativa sem conclusao numerica explicita no texto.")
    r = fx.analyze_abcd_record(text)
    assert r.declared_score is None
    assert r.score_comparison_status == "nao_avaliavel_escore_final_nao_declarado_ou_ambiguo"


def test_abcd_escore_final_duas_ancoras_divergentes_fica_ambiguo():
    text = _abcd_text(1, 4, 3, 2, "Resultado final (4.2) e, mais adiante, pontuacao final (5.0) contraditoria.")
    r = fx.analyze_abcd_record(text)
    assert r.declared_score is None
    assert r.score_comparison_status == "nao_avaliavel_escore_final_nao_declarado_ou_ambiguo"


def test_abcd_soma_ponderada_nao_captura_componente_intermediario_caso_real_gemini_0019():
    # Caso real: Gemini/HAM_0000019 (full_scale_matrix/gemini-3.1-flash-lite/
    # call_log_main.jsonl). O bug original capturava "2" (componente
    # assimetria, dentro do detalhamento "soma ponderada: Assimetria
    # (2*1.3=2.6)...") como se fosse o escore final. O escore final real,
    # declarado em "Soma total = ... = 5.7", deve ser 5.7.
    explicacao = (
        "Calculo da soma ponderada: Assimetria (2 * 1.3 = 2.6) + Bordas (6 * 0.1 = 0.6) "
        "+ Cor (3 * 0.5 = 1.5) + Estruturas (2 * 0.5 = 1.0). Soma total = 2.6 + 0.6 + 1.5 + 1.0 = 5.7. "
        "Com base no criterio de pontuacao estabelecido, o valor de 5.7 indica uma lesao "
        "classificada como maligna (> 5.45)."
    )
    text = _abcd_text(2, 6, 3, 2, explicacao)
    r = fx.analyze_abcd_record(text)
    assert r.recomputed_score == 5.7  # 2*1.3 + 6*0.1 + 3*0.5 + 2*0.5 = 2.6+0.6+1.5+1.0
    assert r.declared_score == 5.7
    assert r.declared_score_precision_decimals == 1
    assert r.score_comparison_status == "consistente"
    assert r.derived_classification == "maligna"


def test_abcd_fracao_em_bordas_e_lida_corretamente_caso_real_gpt_0000846():
    # Caso real: GPT/HAM_0000846 (full_scale_matrix/gpt-5.4-nano). O campo
    # bordas='7/8 (...)' era lido como "7" (numerador), nao 0.875 -- o
    # proprio modelo usa 0.875 na conta (explicacao real abaixo).
    text = (
        "assimetria='1 (assimetria moderada perceptivel em um eixo)' "
        "bordas='7/8 (bordas nitidas na maior parte dos quadrantes)' "
        "cor='3 (branco/bege, marrom claro e marrom escuro)' "
        "estruturas='2 (areas sem estrutura e rede pigmentada difusa)' "
        "explicacao='Passo a passo da soma ponderada (pesos: A=1.3, B=0.1, C=0.5, D=0.5):\\n"
        "- A: 1 x 1.3 = 1.30\\n- B: 7/8 = 0.875; 0.875 x 0.1 = 0.0875\\n- C: 3 x 0.5 = 1.50\\n"
        "- D: 2 x 0.5 = 1.00\\nSoma ponderada total = 1.30 + 0.0875 + 1.50 + 1.00 = 3.8875.\\n"
        "Classificacao pelo limiar fornecido: 3.89 < 4.75 => benigna.'"
    )
    r = fx.analyze_abcd_record(text)
    assert r.extractions["bordas"].numeric_value == 0.875
    assert r.recomputed_score == 3.8875  # 1.3*1 + 0.1*0.875 + 0.5*3 + 0.5*2
    assert r.declared_score == 3.8875
    assert r.score_comparison_status == "consistente"


def test_abcd_fracao_sem_contexto_fica_ambigua_nao_erro_automatico():
    # No nivel generico de campo (sem acesso a explicacao), "N/M" nunca e
    # dividido nem lido como numerador por suposicao -- fica em categoria
    # propria, resolvida so por `analyze_abcd_record` com a explicacao.
    tmap = fx.tokens_by_name(fx.tokenize_pydantic_repr("bordas='6/8: motivo'"))
    e = fx.extract_numeric_field(tmap, "bordas", (0, 8))
    assert e.status == "fracao_escala_ou_quociente_ambiguo" and e.numeric_value is None


def test_abcd_fracao_denominador_zero_fica_ambigua():
    tmap = fx.tokens_by_name(fx.tokenize_pydantic_repr("bordas='3/0: motivo'"))
    e = fx.extract_numeric_field(tmap, "bordas", (0, 8))
    assert e.status == "fracao_escala_ou_quociente_ambiguo"


# ---------------------------------------------------------------------------
# Issue 4b (execucao real v3): a divisao automatica de QUALQUER "N/M"
# inflou as inconsistencias do GPT de 16 para 88. Confirmado por
# conferencia dirigida (GPT/HAM_0000056, 0000104, 0000107, texto real):
# quando M == dominio real do campo (bordas até 8, cor até 6, estruturas
# até 5, assimetria até 2) E a propria explicacao usa o NUMERADOR na
# multiplicacao pelo peso, "N/M" significa "obtido/maximo da escala",
# NUNCA deve ser dividido.
# ---------------------------------------------------------------------------
_GPT_ABCD_REAL_ESCALA_0000056 = (
    "assimetria='1/2 — Leve a moderada assimetria no contorno geral.' "
    "bordas='6/8 — Bordas relativamente nítidas e bem delimitadas na maior parte dos quadrantes.' "
    "cor='3/6 — Observam-se principalmente tons (1) vermelho/rosa e (2) marrom claro, além de (3) marrom escuro.' "
    "estruturas='2/5 — Identificam-se áreas com textura/padrão pigmentado pouco homogêneo.' "
    "explicacao='Cálculo da soma ponderada (pesos: A=1.3, B=0.1, C=0.5, D=0.5):\\n"
    "- A: 1 × 1.3 = 1.3\\n- B: 6 × 0.1 = 0.6\\n- C: 3 × 0.5 = 1.5\\n- D: 2 × 0.5 = 1.0\\n"
    "Soma ponderada total = 1.3 + 0.6 + 1.5 + 1.0 = 4.4.\\n"
    "Interpretação pelo limiar fornecido: 4.4 < 4.75 ⇒ classificada como benigna.'"
)


def test_abcd_notacao_escala_usa_numerador_nao_divide_caso_real_gpt_0000056():
    r = fx.analyze_abcd_record(_GPT_ABCD_REAL_ESCALA_0000056)
    assert r.extractions["assimetria"].numeric_value == 1.0  # nao 1/2=0.5
    assert r.extractions["bordas"].numeric_value == 6.0       # nao 6/8=0.75
    assert r.extractions["cor"].numeric_value == 3.0          # nao 3/6=0.5
    assert r.extractions["estruturas"].numeric_value == 2.0   # nao 2/5=0.4
    assert r.recomputed_score == 4.4
    assert r.declared_score == 4.4
    assert r.score_comparison_status == "consistente"


def test_abcd_fracao_sem_linha_de_calculo_correspondente_fica_ambigua_nao_erro():
    # "N/M" presente, mas a explicacao nao mostra NENHUMA linha de calculo
    # usando nem o numerador nem o quociente com o peso certo na posicao
    # esperada -- preservado como ambiguo, nunca classificado como
    # inconsistencia aritmetica so por conta da notacao de fracao.
    text = (
        "assimetria='6/8 — motivo qualquer' bordas='1 — motivo' cor='1 — motivo' "
        "estruturas='1 — motivo' "
        "explicacao='Nenhum detalhamento numerico foi fornecido, apenas a conclusao final: "
        "pontuacao final e 2.0, lesao benigna.'"
    )
    r = fx.analyze_abcd_record(text)
    assert r.extractions["assimetria"].status == "fracao_escala_ou_quociente_ambiguo"
    assert r.extractions["assimetria"].numeric_value is None
    assert r.score_comparison_status == "nao_avaliavel_componentes_insuficientes"
    assert any("fracao_nao_desambiguada" in f for f in r.arithmetic_findings)


def test_abcd_resultado_em_prosa_sem_igual_caso_real_gemini_0005644():
    # Caso real: Gemini/HAM_0005644. "A soma total e 3.7." nao tem "=" nem
    # "resultado final"/"pontuacao final" adjacente -- o fallback de ultimo
    # "=" pegava, por coincidencia, o termo intermediario de Estruturas
    # (tambem "= 1.0"), produzindo declarado=1.0 em vez de 3.7.
    text = _abcd_text(
        1, 4, 2, 2,
        "A pontuação calculada é: Assimetria (1 * 1.3 = 1.3) + Bordas (4 * 0.1 = 0.4) + "
        "Cor (2 * 0.5 = 1.0) + Estruturas (2 * 0.5 = 1.0). A soma total é 3.7. Como o valor "
        "de 3.7 é inferior a 4.75, a lesão é classificada como benigna."
    )
    r = fx.analyze_abcd_record(text)
    assert r.recomputed_score == 3.7
    assert r.declared_score == 3.7
    assert r.score_comparison_status == "consistente"


def test_abcd_resultado_da_soma_ponderada_e_caso_real_gemini_0005976():
    # Texto real (verbatim, acentuacao preservada -- o conector "e"/"foi"/"de"
    # da ancora VERBO exige literalmente "e" ACENTUADO; sem o acento, o texto
    # nao bate e cai no fallback de ultimo "=", reproduzindo o bug original).
    text = _abcd_text(
        0, 2, 2, 2,
        "A pontuação final é calculada da seguinte forma: Assimetria (0 * 1.3 = 0) + "
        "Bordas (2 * 0.1 = 0.2) + Cor (2 * 0.5 = 1.0) + Estruturas (2 * 0.5 = 1.0). "
        "O resultado da soma ponderada é 2.2. Como este valor é inferior a 4.75, a lesão "
        "se enquadra na categoria de lesão benigna."
    )
    r = fx.analyze_abcd_record(text)
    assert r.recomputed_score == 2.2
    assert r.declared_score == 2.2
    assert r.score_comparison_status == "consistente"


def test_abcd_ancora_verbo_nao_reintroduz_bug_soma_ponderada_colon():
    # Garante que a nova ancora "soma total/resultado ... e/foi/de" NAO
    # bate em "soma ponderada: Assimetria (2 * 1.3..." (dois pontos, nao
    # verbo) -- o caso real Gemini/HAM_0000019 continua resolvido só pelo
    # fallback de ultimo "=" ou pela ancora "valor de".
    explicacao = (
        "Calculo da soma ponderada: Assimetria (2 * 1.3 = 2.6) + Bordas (6 * 0.1 = 0.6) "
        "+ Cor (3 * 0.5 = 1.5) + Estruturas (2 * 0.5 = 1.0). Soma total = 2.6 + 0.6 + 1.5 + 1.0 = 5.7. "
        "Com base no criterio de pontuacao estabelecido, o valor de 5.7 indica uma lesao "
        "classificada como maligna (> 5.45)."
    )
    assert not fx.ABCD_EXPLICACAO_FINAL_SCORE_RE_VERBO.search(
        "soma ponderada: Assimetria (2 * 1.3"
    )
    score, precision = fx._extract_abcd_declared_score(explicacao)
    assert score == 5.7


def test_formula_incorreta_do_proprio_modelo_e_distinta_de_erro_de_parser_caso_real_gpt_0000362():
    # Caso real: GPT/HAM_0000362. O MODELO declara pesos errados na propria
    # explicacao ("pesos: A=1.3, B=1, C=0.5, D=0.5" -- deveria ser B=0.1) e
    # soma com esse peso errado (6*1=6.0, total=10.8). O recomputado usa o
    # peso REAL do prompt (0.1), nunca o que o modelo afirma ter usado --
    # por isso a inconsistencia aqui e um achado real (erro de formula do
    # agente), nao um bug de extracao.
    text = _abcd_text(
        1, 6, 4, 3,
        "Calculo da soma ponderada (pesos: A=1.3, B=1, C=0.5, D=0.5):\\n"
        "- Assimetria: 1 x 1.3 = 1.3\\n- Bordas: 6 x 1 = 6.0\\n- Cor: 4 x 0.5 = 2.0\\n"
        "- Estruturas: 3 x 0.5 = 1.5\\nSoma ponderada total = 1.3 + 6.0 + 2.0 + 1.5 = 10.8"
    )
    r = fx.analyze_abcd_record(text)
    assert r.recomputed_score == 5.4  # pesos REAIS do prompt: 1.3+0.6+2.0+1.5
    assert r.declared_score == 10.8  # peso errado do proprio modelo para bordas (1, nao 0.1)
    assert r.score_comparison_status == "inconsistencia_aritmetica"


def test_abcd_limite_exato_4_75_fica_ambiguo_nao_forcado():
    assert fx._abcd_derived_classification(4.75) == "limite_ambiguo_nao_especificado_pelo_prompt"
    assert fx._abcd_derived_classification(5.45) == "limite_ambiguo_nao_especificado_pelo_prompt"
    assert fx._abcd_derived_classification(4.74) == "benigna"
    assert fx._abcd_derived_classification(5.46) == "maligna"


# ---------------------------------------------------------------------------
# Menzies -- regra incompleta preservada como regra_nao_confirmada
# ---------------------------------------------------------------------------
def _menzies_text(pos_values, neg_values, explicacao):
    pos = ", ".join(f"{f}='{v}. x'" for f, v in zip(fx.MENZIES_POSITIVE_FIELDS, pos_values))
    neg = ", ".join(f"{f}='{v}. x'" for f, v in zip(fx.MENZIES_NEGATIVE_FIELDS, neg_values))
    return f"positivas=MenziesPositiveAnswer({pos}) negativas=MenziesNegativeAnswer({neg}) explicacao='{explicacao}'"


def test_menzies_melanoma_quando_positiva_e_sem_negativas():
    text = _menzies_text([1, 0, 0, 0, 0, 0, 0], [0, 0], "classificado como melanoma")
    r = fx.analyze_menzies_record(text)
    assert r.positivas_count == 1 and r.negativas_presentes_count == 0
    assert r.derived_classification == "melanoma"


def test_menzies_suspeita_quando_1_negativa_presente():
    text = _menzies_text([0, 0, 0, 0, 0, 0, 0], [1, 0], "suspeita de melanoma")
    r = fx.analyze_menzies_record(text)
    assert r.negativas_presentes_count == 1
    assert r.derived_classification == "suspeita"


def test_menzies_benigna_quando_0_positivas_e_2_negativas():
    text = _menzies_text([0, 0, 0, 0, 0, 0, 0], [1, 1], "lesao benigna")
    r = fx.analyze_menzies_record(text)
    assert r.derived_classification == "benigna"


def test_menzies_combinacao_nao_especificada_fica_regra_nao_confirmada():
    # positivas==0 e negativas_presentes==0 -- combinacao fora da regra literal do prompt.
    text = _menzies_text([0, 0, 0, 0, 0, 0, 0], [0, 0], "ambiguo")
    r = fx.analyze_menzies_record(text)
    assert r.derived_classification == "regra_nao_confirmada"
    # positivas>=1 e negativas_presentes==2 -- idem.
    text2 = _menzies_text([1, 0, 0, 0, 0, 0, 0], [1, 1], "ambiguo")
    r2 = fx.analyze_menzies_record(text2)
    assert r2.derived_classification == "regra_nao_confirmada"


# ---------------------------------------------------------------------------
# SPCL -- pesos 2/1, nunca contagem simples de "sim"
# ---------------------------------------------------------------------------
def _spcl_text(major_values, minor_values, explicacao):
    parts = []
    for f, v in zip(fx.SPCL_MAJOR_FIELDS, major_values):
        parts.append(f"{f}='{v}, x'")
    for f, v in zip(fx.SPCL_MINOR_FIELDS, minor_values):
        parts.append(f"{f}='{v}, x'")
    return " ".join(parts) + f" explicacao='{explicacao}'"


def test_spcl_peso_maior_conta_2_pontos_nao_1():
    # 1 criterio maior presente (2 pts) + 0 menores = 2 pts -> abaixo do limiar 3.
    text = _spcl_text(["Sim", "Nao", "Nao"], ["Nao", "Nao", "Nao", "Nao"], "menor probabilidade")
    r = fx.analyze_spcl_record(text)
    assert r.recomputed_score == 2.0
    assert r.derived_classification == "menor_probabilidade"


def test_spcl_limiar_exato_3_e_suspeita():
    # 1 maior (2) + 1 menor (1) = 3 -- limiar >=3 definido no prompt, inclusivo.
    text = _spcl_text(["Sim", "Nao", "Nao"], ["Sim", "Nao", "Nao", "Nao"], "pontuacao total 3, suspeita")
    r = fx.analyze_spcl_record(text)
    assert r.recomputed_score == 3.0
    assert r.derived_classification == "suspeita"


def test_spcl_contagem_simples_de_sim_estaria_errada_sem_pesos():
    # 3 "sim" entre criterios MENORES (3*1=3, suspeita) vs 3 "sim" entre MAIORES (3*2=6, tambem suspeita)
    # mas o valor numerico deve refletir o peso, nao so a contagem -- este teste trava a diferenca.
    text_menores = _spcl_text(["Nao", "Nao", "Nao"], ["Sim", "Sim", "Sim", "Nao"], "x")
    text_maiores = _spcl_text(["Sim", "Sim", "Sim"], ["Nao", "Nao", "Nao", "Nao"], "x")
    r_menores = fx.analyze_spcl_record(text_menores)
    r_maiores = fx.analyze_spcl_record(text_maiores)
    assert r_menores.recomputed_score == 3.0
    assert r_maiores.recomputed_score == 6.0  # nao 3 -- prova que o peso 2 foi aplicado, nao contagem simples


# ---------------------------------------------------------------------------
# Eixo 4 -- sentido normalizado e padrao de concordancia
# ---------------------------------------------------------------------------
def test_sentido_spcl_nunca_e_positivo():
    assert fx.spcl_sentido("suspeita") == fx.SENTIDO_INTERMEDIARIO
    assert fx.spcl_sentido("menor_probabilidade") == fx.SENTIDO_NEGATIVO
    assert fx.spcl_sentido("qualquer_coisa_desconhecida") == fx.SENTIDO_NAO_EXTRAIVEL


def test_concordance_pattern_unanimidade_binaria():
    assert fx.concordance_pattern(fx.SENTIDO_POSITIVO, fx.SENTIDO_POSITIVO, fx.SENTIDO_POSITIVO) == "unanimidade_binaria"


def test_concordance_pattern_presenca_intermediaria():
    assert fx.concordance_pattern(fx.SENTIDO_NEGATIVO, fx.SENTIDO_INTERMEDIARIO, fx.SENTIDO_NEGATIVO) == "presenca_categoria_intermediaria"


def test_concordance_pattern_divergente_sem_intermediario():
    assert fx.concordance_pattern(fx.SENTIDO_POSITIVO, fx.SENTIDO_NEGATIVO, fx.SENTIDO_NEGATIVO) == "divergente"


def test_concordance_pattern_nao_extraivel_parcial_tem_prioridade():
    assert fx.concordance_pattern(fx.SENTIDO_NAO_EXTRAIVEL, fx.SENTIDO_POSITIVO, fx.SENTIDO_POSITIVO) == "classificacao_nao_extraivel_parcial"


# ---------------------------------------------------------------------------
# Resolução oficial do sumarizador -- sem fallback para classified_status
# ---------------------------------------------------------------------------
def test_sumarizador_contrato_ok_indeterminado_e_valido_nao_e_erro():
    # Caso real GPT/HAM_0000005: decision_status=ok, decisao_final=indeterminado,
    # classified_status=nao_reconhecido (divergente, mas IRRELEVANTE aqui).
    decisao, detalhe = fx.resolve_sumarizador_decisao_oficial("ok", "indeterminado")
    assert decisao == "indeterminado"
    assert detalhe == "ok"


def test_sumarizador_contrato_ausente_fica_categoria_propria():
    decisao, detalhe = fx.resolve_sumarizador_decisao_oficial("field_absent", None)
    assert decisao == fx.SUMARIZADOR_DECISAO_CONTRATO_INVALIDO
    assert detalhe == "field_absent"


def test_sumarizador_valor_invalido_fica_categoria_propria():
    decisao, _ = fx.resolve_sumarizador_decisao_oficial("invalid_value", "suspeita de melanoma")
    assert decisao == fx.SUMARIZADOR_DECISAO_CONTRATO_INVALIDO


# ---------------------------------------------------------------------------
# Issue 2 (execucao real): Qwen3-VL/MedGemma nao usam with_structured_output
# -- raw_response_text e prosa livre em markdown, nao str(PydanticModel).
# Exemplos abaixo sao TEXTO REAL capturado dos call logs oficiais
# (experiments/multiagent/local_300_s2_subset_matrix/.../call_log_main.jsonl),
# nao sintetico -- regressao de alta fidelidade.
# ---------------------------------------------------------------------------
_QWEN_ABCD_REAL = (
    "Análise da lesão cutânea com base no algoritmo ABCD de dermoscopia:\n\n"
    "**Critério A: Assimetria**\nA lesão... \n→ **Pontuação: 0**\n\n"
    "**Critério B: Bordas**\nDividindo em 8 quadrantes... 4/8 = 0.5\n→ **Pontuação: 0.5**\n\n"
    "**Critério C: Cor**\nMarrom claro, marrom escuro, branco/bege.\n"
    "→ **Pontuação: 3 (1 para marrom claro, 1 para marrom escuro, 1 para branco/bege)**\n\n"
    "**Critério D: Estruturas Dermoscópicas**\nRede pigmentada, linhas, pontos, globulos.\n"
    "→ **Pontuação: 4 (1 para rede pigmentada, 1 para linhas ramificadas, 1 para pontos, 1 para globulos)**\n\n"
    "**Cálculo da soma ponderada:**\n- Assimetria (A) × peso 1.3 → 0 × 1.3 = 0.0\n"
    "- Bordas (B) × peso 0.1 → 0.5 × 0.1 = 0.05\n- Cor (C) × peso 0.5 → 3 × 0.5 = 1.5\n"
    "- Estruturas Dermoscópicas (D) × peso 0.5 → 4 × 0.5 = 2.0\n\n"
    "→ **Total = 0.0 + 0.05 + 1.5 + 2.0 = 3.55**\n\n**Interpretação:**\n\n"
    "O valor total é **3.55**, que é **inferior a 4.75**.\n\n→ **Conclusão: Lesão benigna.**"
)


def test_abcd_markdown_prosa_qwen_real_e_detectado_e_consistente():
    r = fx.analyze_abcd_record(_QWEN_ABCD_REAL)
    assert r.serialization_format == fx.SERIALIZATION_MARKDOWN_PROSA
    assert r.extractions["assimetria"].numeric_value == 0.0
    assert r.extractions["bordas"].numeric_value == 0.5
    assert r.extractions["cor"].numeric_value == 3.0
    assert r.extractions["estruturas"].numeric_value == 4.0
    assert r.recomputed_score == 3.55
    assert r.declared_score == 3.55
    assert r.score_comparison_status == "consistente"
    assert r.derived_classification == "benigna"
    assert r.declared_classification_text == "benigna"


_MEDGEMMA_ABCD_REAL_COM_THOUGHT = (
    "<unused94>thought\nHere's a thinking process... Let's assign a score of 1... "
    "Sum: 1 + 1 + 1 + 1 = 4 ... The calculated score is 4.<unused95>"
    "Okay, vamos analisar a lesão cutânea na imagem fornecida usando os critérios ABCD de dermoscopia.\n\n"
    "**Análise da Lesão:**\n\n1.  **Assimetria (A):**\n    *   A lesão tem uma forma irregular.\n"
    "    *   Pontuação: **1** (Assimetria em um eixo)\n\n2.  **Bordas (B):**\n"
    "    *   As bordas são relativamente nítidas.\n    *   Pontuação: **1**\n\n"
    "3.  **Cor (C):**\n    *   Tons de marrom.\n    *   Pontuação: **1**\n\n"
    "4.  **Estruturas Dermoscópicas (D):**\n    *   Rede pigmentada.\n    *   Pontuação: **1**\n\n"
    "**Cálculo da Soma Ponderada:**\n\n*   Assimetria (A): 1\n*   Bordas (B): 1\n*   Cor (C): 1\n"
    "*   Estruturas Dermoscópicas (D): 1\n*   **Soma Total:** 1 + 1 + 1 + 1 = 4\n\n**Resultado:**\n\n"
    "*   A pontuação final calculada é 4.\n*   Como 4 é inferior a 4.75, a lesão é classificada como **Benigna**."
)


def test_abcd_markdown_remove_bloco_de_pensamento_medgemma_e_acha_inconsistencia_real():
    # O bloco <unused94>thought...<unused95> (template interno do MedGemma via
    # Ollama) e removido por extract_final_answer ANTES de qualquer extracao --
    # sem isso, nada garante que os 4 primeiros "Pontuação:"/numeros do
    # rascunho em ingles nao contaminassem a extracao.
    r = fx.analyze_abcd_record(_MEDGEMMA_ABCD_REAL_COM_THOUGHT)
    assert r.serialization_format == fx.SERIALIZATION_MARKDOWN_PROSA
    assert r.extractions["assimetria"].numeric_value == 1.0
    assert r.extractions["bordas"].numeric_value == 1.0
    assert r.extractions["cor"].numeric_value == 1.0
    assert r.extractions["estruturas"].numeric_value == 1.0
    # recomputado com pesos reais: 1.3+0.1+0.5+0.5 = 2.4 -- mas o MODELO
    # declara "4" (somou sem peso) -- inconsistencia aritmetica REAL do
    # proprio modelo, nao um bug do parser.
    assert r.recomputed_score == 2.4
    assert r.declared_score == 4.0
    assert r.declared_score_precision_decimals == 0
    assert r.score_comparison_status == "inconsistencia_aritmetica"
    # Apesar da inconsistencia aritmetica, a classificacao derivada do valor
    # CORRETO (2.4) e a declarada pelo modelo (a partir do "4" errado)
    # coincidem neste caso (ambos < 4.75) -- preservado como campos distintos.
    assert r.derived_classification == "benigna"
    assert r.declared_classification_text == "benigna"


_QWEN_MENZIES_REAL = (
    "**Avaliação Dermatoscópica com Método Menzies:**\n\n**Características Positivas:**\n"
    "- **Véu Azul-Branco:** Não observado. Pontuação: **0**\n"
    "- **Múltiplos Pontos Marrons:** Não observados. Pontuação: **0**\n"
    "- **Pseudópodes:** Não observados. Pontuação: **0**\n"
    "- **Streaming Radial:** Não observado. Pontuação: **0**\n"
    "- **Despigmentação Tipo Cicatriz:** Não observada. Pontuação: **0**\n"
    "- **Pontos/Glóbulos Pretos Periféricos:** Não observados. Pontuação: **0**\n"
    "- **Múltiplas Cores:** Apenas uma tonalidade. Pontuação: **0**\n"
    "- **Vários pontos/saliências azul-acinzentados:** Não observados. Pontuação: **0**\n"
    "- **Linhas ramificadas:** Não observadas. Pontuação: **0**\n\n"
    "**Características Negativas:**\n"
    "- **Cor Única:** A lesão exibe uma única cor. Pontuação: **1** (presente)\n"
    "- **Simetria do padrão de pigmentação:** A lesão é simétrica. Pontuação: **1** (presente)\n\n"
    "**Resultado Final:**\nA lesão não apresenta nenhuma característica positiva e possui ambas "
    "as características negativas presentes.\n➡️ **Classificação: Lesão Benigna**"
)


_QWEN_MENZIES_REAL_ESTILO_B = (
    "**Avaliação Dermatoscópica com Método Menzies**\n\n**Características Positivas:**\n"
    "- Véu Azul-Branco: **Ausente** (0)\n- Múltiplos Pontos Marrons: **Ausente** (0)\n"
    "- Pseudópodes: **Ausente** (0)\n- Streaming Radial: **Ausente** (0)\n"
    "- Despigmentação Tipo Cicatriz: **Ausente** (0)\n- Pontos/Glóbulos Pretos Periféricos: **Ausente** (0)\n"
    "- Múltiplas Cores: **Ausente** (0)\n- Vários pontos/saliências azul-acinzentados: **Ausente** (0)\n"
    "- Linhas ramificadas: **Ausente** (0)\n\n**Características Negativas:**\n"
    "- Cor Única: **Presente** (1) — A lesão exibe uma única tonalidade marrom.\n"
    "- Simetria do padrão de pigmentação: **Presente** (1) — A distribuição do pigmento é simétrica.\n\n"
    "**Resultado Final:**\nA lesão apresenta **0 características positivas** e **2 características "
    "negativas presentes**.\n**Classificação: Benigna.**"
)


def test_menzies_markdown_prosa_estilo_b_ausente_presente_caso_real_qwen_0000028():
    # Segundo estilo real confirmado (Qwen3-VL/HAM_0000028, 17/299 lesões
    # do subconjunto) -- nao usa a palavra "Pontuacao", usa
    # "**Ausente** (0)"/"**Presente** (1)". Sem este suporte, o registro
    # caia em formato_nao_reconhecido mesmo sendo claramente interpretavel.
    r = fx.analyze_menzies_record(_QWEN_MENZIES_REAL_ESTILO_B)
    assert r.serialization_format == fx.SERIALIZATION_MARKDOWN_PROSA
    assert r.positivas_count == 0
    assert r.negativas_presentes_count == 2
    assert r.negative_extractions["cor_unica"].numeric_value == 1.0
    assert r.negative_extractions["simetria"].numeric_value == 1.0
    assert r.derived_classification == "benigna"


def test_menzies_markdown_prosa_qwen_real_mapeia_ordem_correta_das_negativas():
    r = fx.analyze_menzies_record(_QWEN_MENZIES_REAL)
    assert r.serialization_format == fx.SERIALIZATION_MARKDOWN_PROSA
    assert r.positivas_count == 0
    assert r.negativas_presentes_count == 2
    # Ordem real do prompt e Cor Unica primeiro, Simetria depois -- mapeamento
    # explicito, nao a ordem da tupla do schema (simetria, cor_unica).
    assert r.negative_extractions["cor_unica"].numeric_value == 1.0
    assert r.negative_extractions["simetria"].numeric_value == 1.0
    assert r.derived_classification == "benigna"
    assert r.declared_classification_text == "benigna"


_QWEN_SPCL_REAL = (
    "**Análise da Lesão Cutânea (Checklist de Sete Pontos)**\n\n**Critérios Maiores (2 pontos cada):**\n\n"
    "1. **Padrão de pigmentação atípico:**\n   - Observado.\n   → **Pontuação: 2**\n\n"
    "2. **Véu azul-branco irregular:**\n   - Não observado.\n   → **Pontuação: 0**\n\n"
    "3. **Vasos atípicos:**\n   - Não observado.\n   → **Pontuação: 0**\n\n"
    "**Critérios Menores (1 ponto cada):**\n\n"
    "4. **Padrão de retículo irregular:**\n   - Não observado.\n   → **Pontuação: 0**\n\n"
    "5. **Padrão de glóbulos irregulares:**\n   - Não observado.\n   → **Pontuação: 0**\n\n"
    "6. **Hiperpigmentação localizada:**\n   - Observado.\n   → **Pontuação: 1**\n\n"
    "7. **Regressão:**\n   - Não observado.\n   → **Pontuação: 0**\n\n**Resultado Final:**\n\n"
    "**Pontuação Total: 2 + 0 + 0 + 0 + 0 + 1 + 0 = 3 pontos**\n\n"
    "➡️ **A lesão será considerada suspeita para melanoma.**"
)


def test_spcl_markdown_prosa_qwen_real_soma_direta_sem_reaplicar_peso():
    r = fx.analyze_spcl_record(_QWEN_SPCL_REAL)
    assert r.serialization_format == fx.SERIALIZATION_MARKDOWN_PROSA
    # "Pontuacao Total: 2+0+0+0+0+1+0 = 3 pontos" NAO deve contaminar a
    # extracao posicional dos 7 criterios (o regex exige "Pontuacao:" sem
    # a palavra "Total" entre elas).
    assert r.recomputed_score == 3.0
    assert r.derived_classification == "suspeita"
    assert r.declared_classification_text == "suspeita"


def test_abcd_formato_nao_reconhecido_nao_e_erro_do_modelo():
    r = fx.analyze_abcd_record("Recuso-me a analisar esta imagem por motivos eticos.")
    assert r.serialization_format == fx.SERIALIZATION_NAO_RECONHECIDO
    assert r.score_comparison_status == "nao_avaliavel_componentes_insuficientes"


def test_preprocess_raw_text_vazio_tem_motivo_proprio():
    text, problem = fx.preprocess_raw_text(None)
    assert text is None and problem == "raw_response_text_vazio_ou_ausente"


def test_preprocess_raw_text_sem_template_e_passagem_neutra():
    text, problem = fx.preprocess_raw_text("texto comum sem bloco de pensamento")
    assert text == "texto comum sem bloco de pensamento"
    assert problem is None
