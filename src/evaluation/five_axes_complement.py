"""Complemento dos cinco eixos da qualificação, adaptado ao protocolo
final do multiagente S2 (300 lesões congeladas, 4 modelos).

Contexto (ver `docs/reconstruction/36_five_axes_vs_qualitative_review_scope_survey.md`
e `docs/reconstruction/37_five_axes_complement_implementation.md`): a
qualificação avaliava cinco eixos (conformidade estrutural, consistência
aritmética ABCD, aderência ao limiar declarado, concordância
inter-métodos, calibração/frequência da incerteza) que a revisão
qualitativa de fidelidade textual (10 critérios) não cobre -- esta é
uma ADAPTAÇÃO desses eixos ao protocolo final (contrato de decisão,
call logs reais), definida DEPOIS da coleta, não uma reconstrução do
código original da qualificação (que não existe neste repositório).

Nenhuma chamada nova a LLM/API/Ollama. Só leitura e parsing de texto já
salvo (`raw_response_text`) e dos campos já estruturados do pipeline
(`call_status`, `decision_status`, `decisao_final`). Todas as regras
numéricas (fórmula ABCD, pesos, limiares) vêm literalmente dos prompts
reais em `src/agents/agents.py` (`ABCDDiagnosticAgent.analyze_lesion`,
`MenziesDiagnosticAgent.analyze_lesion`, `SPCLDiagnosticAgent.analyze_lesion`)
-- nunca da prosa que o próprio modelo escreve na `explicacao` (o modelo
pode errar a própria conta; é exatamente isso que este módulo verifica).

Heurísticas de extração são APROXIMADAS e versionadas (mesmo espírito de
`src.evaluation.case_status_v2`/`src.evaluation.explicit_decision_contract`):
qualquer ambiguidade cai em categoria própria ("nao_avaliavel"/
"nao_extraivel"/"regra_nao_confirmada"), nunca é forçada numa categoria
só para fechar uma soma.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from src.evaluation.response_template_extraction import (
    PROBLEM_STATUSES as _TEMPLATE_PROBLEM_STATUSES,
    extract_final_answer as _extract_final_answer,
)

PARSER_VERSION = "five_axes_complement_v4_2026_11_27_desambiguacao_fracao_escala_vs_quociente"

# ---------------------------------------------------------------------------
# Formato de serialização efetivamente encontrado -- achado real (ver
# docs/reconstruction/37_...md, correções 2026-11-26): Gemini/GPT usam
# `with_structured_output` (saída = `str(PydanticModel)`); Qwen3-VL/
# MedGemma (Ollama, sem `with_structured_output`, confirmado em
# `docs/reconstruction/15_multiagent_experimental_matrix.md §6.3`) devolvem
# PROSA LIVRE em markdown com a mesma informação (pontuações, pesos,
# limiares), nunca um objeto estruturado. Isso NÃO é falha do modelo nem
# do parser -- é uma diferença real e esperada de serialização entre
# provedores. MedGemma adicionalmente concatena um bloco de
# cadeia-de-pensamento interna do template de chat
# (`<unused94>thought ... <unused95>`) ANTES da resposta final de fato
# -- `src.evaluation.response_template_extraction.extract_final_answer`
# (já validado, usado pela revisão qualitativa) remove esse bloco quando
# presente; é aplicado aqui, em TODOS os registros de TODOS os modelos,
# antes de qualquer tentativa de extração (passagem neutra/idempotente
# para textos sem o bloco -- `status=no_template_detected`, texto
# inalterado).
# ---------------------------------------------------------------------------
SERIALIZATION_PYDANTIC_REPR = "pydantic_repr"
SERIALIZATION_MARKDOWN_PROSA = "markdown_prosa"
SERIALIZATION_NAO_RECONHECIDO = "formato_nao_reconhecido"
SERIALIZATION_CONTEUDO_AUSENTE_OU_INVALIDO_APOS_TEMPLATE = "conteudo_ausente_ou_invalido_apos_extracao_template"

_MARKDOWN_PONTUACAO_RE = re.compile(r"\bPontua[cç][aã]o:?\s*\**\s*(\d+(?:[.,]\d+)?)", re.IGNORECASE)


def _markdown_pontuacao_matches(text: str) -> list[str]:
    return [m.group(1) for m in _MARKDOWN_PONTUACAO_RE.finditer(text)]


def preprocess_raw_text(raw_response_text: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Aplica `extract_final_answer` (remoção do bloco de pensamento,
    quando presente) e devolve ``(texto_final, status_problema_ou_None)``.
    ``status_problema`` só é não-``None`` quando o próprio template de
    chat está incompleto/vazio após a extração -- nunca quando o modelo
    simplesmente não usou nenhum template (caso normal de Gemini/GPT/
    Qwen3-VL, que não tem esse bloco)."""
    if not raw_response_text:
        return None, "raw_response_text_vazio_ou_ausente"
    extraction = _extract_final_answer(raw_response_text)
    if extraction.status in _TEMPLATE_PROBLEM_STATUSES:
        return None, extraction.status
    return extraction.final_answer_text, None

# ---------------------------------------------------------------------------
# 0. Especificação real (literal dos prompts, `src/agents/agents.py`) --
#    fonte de verdade ÚNICA para fórmula/pesos/domínios/limiares. Nunca
#    lida da `explicacao` do modelo.
# ---------------------------------------------------------------------------

# ABCD -- pesos e limiares literais do prompt (agents.py:414-415).
ABCD_WEIGHTS = {"assimetria": 1.3, "bordas": 0.1, "cor": 0.5, "estruturas": 0.5}
ABCD_THRESHOLD_BENIGNA_SUSPEITA = 4.75  # <4.75 benigna; >4.75 e <5.45 suspeita
ABCD_THRESHOLD_SUSPEITA_MALIGNA = 5.45  # >5.45 maligna
# Domínio por campo, conforme o PROMPT (agents.py:403-413) -- note que o
# limite inferior de cor/estruturas no prompt (0, se nenhuma cor/estrutura
# presente) DIVERGE do texto do `Field(description=...)` em
# `src/agents/schemas.py:10-13` ("Valor de 1 a 6"/"Valor de 1 a 5"). Esta
# divergência é uma lacuna de especificação real, documentada e NUNCA
# resolvida por suposição -- ver `ABCD_DOMAIN_SPEC_AMBIGUITY` abaixo.
ABCD_DOMAIN_PROMPT = {"assimetria": (0, 2), "bordas": (0, 8), "cor": (0, 6), "estruturas": (0, 5)}
ABCD_DOMAIN_SCHEMA_FIELD_TEXT = {"assimetria": (0, 2), "bordas": (0, 8), "cor": (1, 6), "estruturas": (1, 5)}
# Comportamento nos limites exatos (4.75 e 5.45) NÃO é especificado pelo
# prompt ("inferior a 4.75" / "superior a 4.75 ... inferior a 5.45" /
# "maior que 5.45" -- os valores exatos 4.75 e 5.45 não caem em nenhuma
# das três frases). Reportado como ambiguidade de limite, não resolvido
# por escolha própria (nem "abre para baixo" nem "abre para cima").

# Menzies -- regra literal do prompt (agents.py:493-494). A regra cobre
# só 4 das 6 combinações possíveis de (positivas>=1 ou positivas==0) x
# (negativas_presentes em 0,1,2) -- as 2 combinações não cobertas ficam
# como "regra_nao_confirmada", nunca resolvidas por extrapolação:
#   positivas==0 e negativas_presentes==0  -> NÃO ESPECIFICADO
#   positivas>=1 e negativas_presentes==2  -> NÃO ESPECIFICADO
# Also: o prompt (agents.py:479-488) pede 9 características positivas,
# mas `MenziesPositiveAnswer` (schemas.py:17-27) só tem 7 campos --
# "Vários pontos/saliências azul-acinzentados" e "Linhas ramificadas"
# não têm onde ser declarados estruturadamente. positivas_count aqui é
# necessariamente sobre os 7 campos existentes no schema, não os 9 do
# prompt -- lacuna de especificação preexistente, não introduzida aqui.
MENZIES_POSITIVE_FIELDS = (
    "veu_azul_branco", "multiplos_pontos_marrons", "pseudopodes", "streaming_radial",
    "despigmentacao_tipo_cicatriz", "pontos_pretos_perifericos", "multiplas_cores",
)
MENZIES_NEGATIVE_FIELDS = ("simetria", "cor_unica")

# SPCL -- pesos e limiar literais do prompt (agents.py:558-568): critérios
# maiores = 2 pontos, menores = 1 ponto, limiar >=3 => "suspeita para
# melanoma"; <3 => "menor probabilidade de malignidade" (SPCL é um
# protocolo de DOIS níveis só -- nunca um terceiro nível "maligna"/
# "benigna" equivalente ao ABCD; preservado assim deliberadamente).
SPCL_MAJOR_FIELDS = ("padrao_de_pigmentacao_atipico", "veu_azul_branco_irregular", "vasos_atipicos")
SPCL_MINOR_FIELDS = (
    "padrao_de_reticulo_irregular", "padrao_de_globulos_irregulares",
    "hiperpigmentacao_localizada", "regressao",
)
SPCL_THRESHOLD_SUSPEITA = 3


# ---------------------------------------------------------------------------
# 1. Tokenizador genérico de `str(PydanticModel)` -- field='valor' ou
#    field=ClasseAninhada(...). Não assume nomes de campo fixos; detecta
#    estrutura inesperada devolvendo None (nunca lança excessão silenciosa,
#    nunca adivinha).
# ---------------------------------------------------------------------------
@dataclass
class ReprToken:
    name: str
    raw_value: str
    kind: str  # "quoted" ou "nested"


def tokenize_pydantic_repr(text: str) -> Optional[list[ReprToken]]:
    """Faz o parsing de `str(SomeModel(...))` (o formato real salvo em
    `raw_response_text` para os papéis diagnósticos -- confirmado em
    `src/multiagent/vlm_direct.py`: `raw_text = str(result_dict.get(diag_key))`).
    Devolve `None` se a estrutura não bater com o padrão esperado em
    algum ponto (extração insuficiente) -- nunca lança excessão para o
    chamador, nunca devolve um resultado parcial silencioso."""
    if not text:
        return None
    tokens: list[ReprToken] = []
    i, n = 0, len(text)
    name_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=")
    while i < n:
        m = name_re.match(text, i)
        if not m:
            return None
        name = m.group(1)
        i = m.end()
        if i >= n:
            return None
        ch = text[i]
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == quote:
                    break
                j += 1
            if j >= n:
                return None
            tokens.append(ReprToken(name=name, raw_value=text[i + 1:j], kind="quoted"))
            i = j + 1
        elif ch.isalpha():
            k = text.find("(", i)
            if k == -1:
                return None
            depth = 1
            j = k + 1
            while j < n and depth > 0:
                if text[j] == "(":
                    depth += 1
                elif text[j] == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                return None
            tokens.append(ReprToken(name=name, raw_value=text[k + 1:j - 1], kind="nested"))
            i = j
        else:
            return None
        # Separador entre campos -- ' ' no nível de topo (`str(Modelo)`),
        # ', ' quando o campo é um valor aninhado renderizado via
        # `repr()` (Pydantic usa separadores diferentes para __str__ vs
        # __repr__ -- confirmado comparando ABCD/SPCL reais, sem vírgula,
        # com os campos internos de Menzies, com vírgula). Aceita os
        # dois, nunca assume um fixo.
        if i < n and text[i] == ",":
            i += 1
        if i < n and text[i] == " ":
            i += 1
    return tokens


def tokens_by_name(tokens: list[ReprToken]) -> dict[str, ReprToken]:
    return {t.name: t for t in tokens}


# ---------------------------------------------------------------------------
# 2. Extração do número inicial de um campo "valor: motivo"/"valor. motivo"
#    (padrão observado nos 4 modelos -- separador varia entre ':' e '.',
#    por isso a extração não depende de um separador fixo, só do número
#    no início da string).
#
#    ACHADO REAL (conferência dirigida 2026-11-26/27, GPT): campos ABCD
#    frequentemente começam com notação "N/M" -- MAS essa notação tem
#    DOIS sentidos reais e conflitantes no próprio corpus, nunca
#    resolvidos por suposição:
#      (a) "pontuação obtida/máximo da escala" -- M é o próprio domínio
#          do campo (bordas até 8, cor até 6, estruturas até 5,
#          assimetria até 2) e o valor usado é N diretamente. Confirmado
#          em GPT/HAM_0000056,0000104,0000107: a própria `explicacao`
#          calcula "A: 1 × 1.3", "B: 6 × 0.1", "C: 4 × 0.5" -- usa o
#          NUMERADOR, nunca o quociente.
#      (b) fração a ser efetivamente dividida -- confirmado em
#          GPT/HAM_0000846 (bordas='7/8'): a própria `explicacao`
#          calcula "B: 7/8 = 0.875; 0.875 × 0.1 = 0.0875" -- usa o
#          QUOCIENTE.
#    A correção anterior (v3) dividia SEMPRE, o que inflou artificialmente
#    as inconsistências do GPT (16 -> 88) ao tratar casos do tipo (a)
#    como se fossem do tipo (b). A decisão correta não pode vir só do
#    campo isolado -- precisa conferir, na PRÓPRIA `explicacao` do
#    registro, qual valor (N ou N/M) o modelo de fato usou na linha de
#    cálculo daquele campo (ver `_resolve_abcd_fraction_field` em
#    `analyze_abcd_record`, abaixo). Aqui, no nível genérico de campo,
#    uma notação "N/M" sem essa confirmação cruzada vira status próprio
#    `fracao_escala_ou_quociente_ambiguo` -- NUNCA dividido
#    automaticamente, nunca contado como erro aritmético por si só.
# ---------------------------------------------------------------------------
_LEADING_FRACTION_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)")
_LEADING_NUMBER_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)")


@dataclass
class FieldExtraction:
    field_name: str
    present: bool  # token existe no repr
    raw_value: Optional[str]
    numeric_value: Optional[float]
    domain_ok_prompt: Optional[bool]  # None se numeric_value is None
    status: str  # ver _FIELD_STATUSES


_FIELD_STATUSES = (
    "ok",
    "campo_ausente",         # token não encontrado na estrutura
    "campo_vazio",           # token encontrado, valor vazio ("")
    "sem_numero_inicial",    # token com texto, mas sem número reconhecível no início
    "fora_do_dominio_prompt",  # número extraído, mas fora do intervalo do PROMPT
    "fracao_escala_ou_quociente_ambiguo",  # "N/M" sem confirmação de qual sentido se aplica
)


def extract_numeric_field(tokens_map: dict[str, ReprToken], field_name: str,
                           domain_prompt: Optional[tuple[int, int]]) -> FieldExtraction:
    tok = tokens_map.get(field_name)
    if tok is None:
        return FieldExtraction(field_name, False, None, None, None, "campo_ausente")
    raw = tok.raw_value
    if raw.strip() == "":
        return FieldExtraction(field_name, True, raw, None, None, "campo_vazio")
    if _LEADING_FRACTION_RE.match(raw):
        # Notação "N/M" sem contexto para desambiguar aqui (só
        # `analyze_abcd_record` tem acesso à `explicacao` para resolver
        # -- ver comentário acima). Campos fora do ABCD (Menzies/SPCL)
        # nunca exibiram esta notação nesta conferência; se aparecerem,
        # ficam igualmente ambíguos, nunca divididos por suposição.
        return FieldExtraction(field_name, True, raw, None, None, "fracao_escala_ou_quociente_ambiguo")
    m = _LEADING_NUMBER_RE.match(raw)
    if not m:
        return FieldExtraction(field_name, True, raw, None, None, "sem_numero_inicial")
    num = float(m.group(1).replace(",", "."))
    domain_ok = None
    status = "ok"
    if domain_prompt is not None:
        lo, hi = domain_prompt
        domain_ok = (lo <= num <= hi)
        if not domain_ok:
            status = "fora_do_dominio_prompt"
    return FieldExtraction(field_name, True, raw, num, domain_ok, status)


_SIM_NAO_RE = re.compile(r"^\s*(sim|n[aã]o)\b", re.IGNORECASE)


def extract_sim_nao_field(tokens_map: dict[str, ReprToken], field_name: str) -> FieldExtraction:
    tok = tokens_map.get(field_name)
    if tok is None:
        return FieldExtraction(field_name, False, None, None, None, "campo_ausente")
    raw = tok.raw_value
    if raw.strip() == "":
        return FieldExtraction(field_name, True, raw, None, None, "campo_vazio")
    m = _SIM_NAO_RE.match(raw)
    if not m:
        return FieldExtraction(field_name, True, raw, None, None, "sem_numero_inicial")
    value = 1.0 if m.group(1).lower() == "sim" else 0.0
    return FieldExtraction(field_name, True, raw, value, True, "ok")


# ---------------------------------------------------------------------------
# 3. ABCD -- Eixo 1 (estrutura) + Eixo 2 (aritmética) + Eixo 3 (coerência).
# ---------------------------------------------------------------------------
ABCD_EXPLICACAO_FINAL_SCORE_RE_EQ = re.compile(r"=\s*(\d+(?:[.,]\d+)?)\D")
# ACHADO REAL (Gemini/HAM_0000019, apontado pelo pesquisador): a âncora
# "soma ponderada" NUNCA deve ser usada aqui -- no texto real, ela é
# seguida IMEDIATAMENTE pelo detalhamento passo-a-passo entre parênteses
# ("soma ponderada: Assimetria (2 * 1.3 = 2.6) + ..."), então a janela
# de 20 caracteres capturava "2" (o componente assimetria), não o
# resultado final (5.7, só aparece depois de "Soma total = ... ="). Só
# "resultado final"/"pontuação final" são usadas aqui, porque nos textos
# reais observados elas aparecem ADJACENTES ao valor final de fato, sem
# um detalhamento numérico interposto. "soma total"/"soma ponderada"
# ficam cobertas pelo fallback de último "=" (mais abaixo), que pega
# corretamente o valor ao final da cadeia de soma.
ABCD_EXPLICACAO_FINAL_SCORE_RE_PARENS = re.compile(
    r"(?:resultado final|pontua[cç][aã]o final)\D{0,20}?\(?\s*(\d+(?:[.,]\d+)?)\s*\)?",
    re.IGNORECASE,
)
# ACHADO REAL (Gemini/HAM_0005644, HAM_0005976, conferência dirigida
# 2026-11-26): quando o resultado final é escrito em prosa SEM "="
# ("A soma total é 3.7.", "O resultado da soma ponderada é 2.2.") e sem
# a frase "resultado final"/"pontuação final" adjacente, a âncora acima
# não batia e o fallback de último "=" (abaixo) pegava, por coincidência
# de valor, um termo INTERMEDIÁRIO da conta (ex.: Estruturas = 1.0, que
# por acaso é o último "=" do texto antes da frase final sem "="),
# produzindo um "escore declarado" silenciosamente errado. Esta âncora
# cobre "resultado [da soma ponderada]"/"soma total"/"valor [total]"/
# "pontuação final [calculada]" seguidos de é/foi/de + número -- exige
# o VERBO/conector adjacente ao número (nunca um ":" seguido de nova
# sub-conta), o que evita reintroduzir o bug original de "soma
# ponderada:" (ver comentário acima).
ABCD_EXPLICACAO_FINAL_SCORE_RE_VERBO = re.compile(
    r"(?:resultado(?:\s+da\s+soma\s+ponderada)?|soma\s+total|valor(?:\s+total)?|"
    r"pontua[cç][aã]o\s+final(?:\s+calculada)?)\s+(?:é|foi|de)\s*\**\(?\s*(\d+(?:[.,]\d+)?)\s*\)?",
    re.IGNORECASE,
)
_ABCD_LABEL_RE = re.compile(r"\b(benigna|suspeita|maligna)\b", re.IGNORECASE)


@dataclass
class ABCDAxisResult:
    serialization_format: str
    extractions: dict[str, FieldExtraction]
    recomputed_score: Optional[float]
    declared_score: Optional[float]
    declared_score_precision_decimals: Optional[int]
    score_comparison_status: str
    arithmetic_findings: list[str]
    derived_classification: str
    declared_classification_text: str


_ABCD_MARKDOWN_KEYWORDS = ("assimetria", "bordas", "cor", "estrutura")


def _looks_like_abcd_markdown_prosa(text: str) -> bool:
    low = text.lower()
    return sum(1 for k in _ABCD_MARKDOWN_KEYWORDS if k in low) >= 3 and len(_markdown_pontuacao_matches(text)) >= 4


def _extract_abcd_fields_markdown(text: str) -> dict[str, FieldExtraction]:
    """Extração posicional: assume que os 4 primeiros `Pontuação: N`
    aparecem na ordem do prompt (Assimetria, Bordas, Cor, Estruturas --
    `agents.py:399-413`). Confirmado nos 2 exemplos reais inspecionados
    (Qwen3-VL e MedGemma) -- heurística, não garantia de formato."""
    fields_order = ("assimetria", "bordas", "cor", "estruturas")
    matches = _markdown_pontuacao_matches(text)
    extractions: dict[str, FieldExtraction] = {}
    for i, f in enumerate(fields_order):
        if i >= len(matches):
            extractions[f] = FieldExtraction(f, False, None, None, None, "campo_ausente")
            continue
        raw_val = matches[i]
        num = float(raw_val.replace(",", "."))
        lo, hi = ABCD_DOMAIN_PROMPT[f]
        domain_ok = lo <= num <= hi
        status = "ok" if domain_ok else "fora_do_dominio_prompt"
        extractions[f] = FieldExtraction(f, True, raw_val, num, domain_ok, status)
    return extractions


def _declared_score_precision(raw_num_str: str) -> int:
    if "." in raw_num_str or "," in raw_num_str:
        sep = "." if "." in raw_num_str else ","
        return len(raw_num_str.split(sep)[1])
    return 0


def _extract_abcd_declared_score(explicacao: str) -> tuple[Optional[float], Optional[int]]:
    """Heurística CONSERVADORA e aproximada (documentada como tal, versão
    `PARSER_VERSION`). Prioridade:

    1. Frase-âncora explícita ("resultado final"/"pontuação final" +
       número, adjacente, sem detalhamento numérico interposto) -- é a
       forma como o modelo declara o veredito, não um termo
       intermediário da conta. Se houver mais de um valor NUMERICAMENTE
       distinto entre as âncoras encontradas, trata como ambíguo
       (`None`) -- nunca escolhe uma por posição. "soma total"/
       "soma ponderada" são deliberadamente EXCLUÍDAS desta lista (ver
       comentário em `ABCD_EXPLICACAO_FINAL_SCORE_RE_PARENS`) -- caem no
       fallback (2).
    2. Na ausência de âncora (1): o número após o ÚLTIMO `=` do texto
       (aproximação de "a soma é escrita como uma cadeia
       `a+b+c+d = parcial = final`, o último `=` tende a ser o
       resultado") -- documentado como heurística mais fraca que (1),
       mas é o que resolve corretamente "Soma total = 2.6+0.6+1.5+1.0 =
       5.7" (caso real Gemini/HAM_0000019).

    A precisão decimal reportada é a da STRING ESCOLHIDA (não a do
    recomputado) -- é "a precisão explicitamente apresentada no escore
    final" pedida pelo pesquisador."""
    anchor_matches = (
        [m.group(1) for m in ABCD_EXPLICACAO_FINAL_SCORE_RE_PARENS.finditer(explicacao)]
        + [m.group(1) for m in ABCD_EXPLICACAO_FINAL_SCORE_RE_VERBO.finditer(explicacao)]
    )
    if anchor_matches:
        distinct_values = {round(float(v.replace(",", ".")), 6) for v in anchor_matches}
        if len(distinct_values) > 1:
            return None, None
        chosen = anchor_matches[-1]
        return float(chosen.replace(",", ".")), _declared_score_precision(chosen)

    eq_matches = [m.group(1) for m in ABCD_EXPLICACAO_FINAL_SCORE_RE_EQ.finditer(explicacao + " ")]
    if not eq_matches:
        return None, None
    chosen = eq_matches[-1]
    return float(chosen.replace(",", ".")), _declared_score_precision(chosen)


def _abcd_derived_classification(score: Optional[float]) -> str:
    if score is None:
        return "nao_avaliavel_sem_escore"
    if score == ABCD_THRESHOLD_BENIGNA_SUSPEITA or score == ABCD_THRESHOLD_SUSPEITA_MALIGNA:
        return "limite_ambiguo_nao_especificado_pelo_prompt"
    if score < ABCD_THRESHOLD_BENIGNA_SUSPEITA:
        return "benigna"
    if score < ABCD_THRESHOLD_SUSPEITA_MALIGNA:
        return "suspeita"
    return "maligna"


_ABCD_FIELD_ORDER = ("assimetria", "bordas", "cor", "estruturas")
# Captura "<multiplicando> <x/×/*> <peso>" -- usado para conferir, na
# PRÓPRIA explicação, se o modelo multiplicou o peso pelo NUMERADOR da
# fração (sentido "obtido/máximo da escala") ou pelo QUOCIENTE (fração
# efetivamente dividida). Pesos literais do prompt, nunca inventados.
_ABCD_WEIGHT_MULT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*[×x\*]\s*(1[.,]3|0[.,]1|0[.,]5)\b")


def _resolve_abcd_fraction_fields(extractions: dict[str, FieldExtraction],
                                   explicacao_text: str) -> dict[str, FieldExtraction]:
    """Para cada campo com status `fracao_escala_ou_quociente_ambiguo`
    (notação "N/M" sem interpretação óbvia -- ver comentário em
    `extract_numeric_field`), confere na própria `explicacao` qual valor
    (numerador N ou quociente N/M) o modelo realmente usou na linha de
    cálculo daquele campo, pela ORDEM esperada (assimetria, bordas, cor,
    estruturas -- mesma ordem do prompt, `agents.py:399-413`, confirmada
    em todos os textos reais inspeccionados) e pelo PESO esperado do
    campo (nunca aceita uma ocorrência cujo peso capturado não bata com
    o peso real do campo -- evita atribuir a linha de cálculo errada a
    um campo por posição coincidente). Sem confirmação inequívoca, o
    campo permanece `fracao_escala_ou_quociente_ambiguo` -- NUNCA
    resolvido por suposição, nunca contado como erro aritmético por si
    só (é tratado como não avaliável para esse componente)."""
    mult_matches = [
        (float(m.group(1).replace(",", ".")), float(m.group(2).replace(",", ".")))
        for m in _ABCD_WEIGHT_MULT_RE.finditer(explicacao_text)
    ] if explicacao_text else []

    resolved = dict(extractions)
    for position, field in enumerate(_ABCD_FIELD_ORDER):
        e = extractions.get(field)
        if e is None or e.status != "fracao_escala_ou_quociente_ambiguo":
            continue
        frac_m = _LEADING_FRACTION_RE.match(e.raw_value or "")
        if not frac_m:
            continue  # não deveria ocorrer (status só é atribuído com esse padrão), mas nunca assume
        numerator, denominator = int(frac_m.group(1)), int(frac_m.group(2))
        if denominator == 0:
            continue
        quotient = numerator / denominator
        expected_weight = ABCD_WEIGHTS[field]

        if position >= len(mult_matches):
            continue  # sem linha de calculo correspondente na posicao esperada -- fica ambiguo
        used_value, used_weight = mult_matches[position]
        if abs(used_weight - expected_weight) > 1e-9:
            continue  # peso nao bate -- nao assume que a linha pertence a este campo

        lo, hi = ABCD_DOMAIN_PROMPT[field]
        if abs(used_value - numerator) < 1e-9:
            domain_ok = lo <= numerator <= hi
            resolved[field] = FieldExtraction(
                field, True, e.raw_value, float(numerator), domain_ok,
                "ok" if domain_ok else "fora_do_dominio_prompt",
            )
        elif abs(used_value - quotient) < 1e-6:
            domain_ok = lo <= quotient <= hi
            resolved[field] = FieldExtraction(
                field, True, e.raw_value, quotient, domain_ok,
                "ok" if domain_ok else "fora_do_dominio_prompt",
            )
        # caso contrario (valor usado na explicacao nao bate com N nem com N/M):
        # permanece fracao_escala_ou_quociente_ambiguo, sem forcar nenhuma leitura.
    return resolved


def analyze_abcd_record(raw_response_text: Optional[str]) -> Optional[ABCDAxisResult]:
    """`None` só quando o texto está vazio/ausente, ou quando o bloco de
    template de chat está incompleto/vazio após `extract_final_answer`
    (``conteudo_ausente_ou_invalido_apos_extracao_template``) -- em
    ambos os casos, o chamador deve contar como não-avaliável, nunca
    descartar silenciosamente."""
    text, template_problem = preprocess_raw_text(raw_response_text)
    if text is None:
        return None

    tokens = tokenize_pydantic_repr(text)
    if tokens is not None:
        serialization = SERIALIZATION_PYDANTIC_REPR
        tmap = tokens_by_name(tokens)
        extractions = {f: extract_numeric_field(tmap, f, ABCD_DOMAIN_PROMPT[f]) for f in ABCD_WEIGHTS}
        explicacao_tok = tmap.get("explicacao")
        text_for_score_and_label = explicacao_tok.raw_value if explicacao_tok else ""
        extractions = _resolve_abcd_fraction_fields(extractions, text_for_score_and_label)
    elif _looks_like_abcd_markdown_prosa(text):
        serialization = SERIALIZATION_MARKDOWN_PROSA
        extractions = _extract_abcd_fields_markdown(text)
        text_for_score_and_label = text
    else:
        serialization = SERIALIZATION_NAO_RECONHECIDO
        extractions = {f: FieldExtraction(f, False, None, None, None, "campo_ausente") for f in ABCD_WEIGHTS}
        text_for_score_and_label = ""

    findings: list[str] = []
    usable = {f: e for f, e in extractions.items() if e.numeric_value is not None}
    recomputed = None
    if len(usable) == 4:
        recomputed = sum(ABCD_WEIGHTS[f] * e.numeric_value for f, e in usable.items())
    else:
        missing = [f for f in ABCD_WEIGHTS if f not in usable]
        if missing:
            findings.append(f"componentes_sem_valor_numerico:{','.join(missing)}")
    for f, e in extractions.items():
        if e.status == "fora_do_dominio_prompt":
            findings.append(f"{f}_fora_do_dominio_prompt:valor={e.numeric_value}")
        elif e.status == "fracao_escala_ou_quociente_ambiguo":
            findings.append(
                f"{f}_fracao_nao_desambiguada:raw={e.raw_value!r} "
                "(nao e erro aritmetico -- sentido de N/M nao confirmado na explicacao)"
            )

    declared_score, declared_precision = (None, None)
    if text_for_score_and_label:
        declared_score, declared_precision = _extract_abcd_declared_score(text_for_score_and_label)

    comparison_status = "nao_avaliavel"
    if recomputed is not None and declared_score is not None and declared_precision is not None:
        recomputed_rounded = round(recomputed, declared_precision)
        if recomputed_rounded == round(declared_score, declared_precision):
            comparison_status = "consistente"
        else:
            comparison_status = "inconsistencia_aritmetica"
            findings.append(
                f"recomputado={recomputed_rounded} declarado={declared_score} "
                f"(precisao={declared_precision} casas)"
            )
    elif recomputed is None:
        comparison_status = "nao_avaliavel_componentes_insuficientes"
    elif declared_score is None:
        comparison_status = "nao_avaliavel_escore_final_nao_declarado_ou_ambiguo"

    declared_label = "nao_extraivel"
    if text_for_score_and_label:
        label_matches = _ABCD_LABEL_RE.findall(text_for_score_and_label)
        if label_matches:
            declared_label = label_matches[-1].lower()

    derived_label = _abcd_derived_classification(recomputed)

    return ABCDAxisResult(
        serialization_format=serialization, extractions=extractions, recomputed_score=recomputed,
        declared_score=declared_score, declared_score_precision_decimals=declared_precision,
        score_comparison_status=comparison_status, arithmetic_findings=findings,
        derived_classification=derived_label, declared_classification_text=declared_label,
    )


# ---------------------------------------------------------------------------
# 4. Menzies -- Eixo 1 + 2 (contagem, não "aritmética ponderada" -- é
#    regra categórica, nunca soma positivas-negativas) + Eixo 3.
# ---------------------------------------------------------------------------
_MENZIES_LABEL_RE = re.compile(r"\b(melanoma|suspeita|benign[ao])\b", re.IGNORECASE)


@dataclass
class MenziesAxisResult:
    serialization_format: str
    positive_extractions: dict[str, FieldExtraction]
    negative_extractions: dict[str, FieldExtraction]
    positivas_count: Optional[int]
    negativas_presentes_count: Optional[int]
    derived_classification: str
    declared_classification_text: str


def _menzies_derived_classification(positivas: Optional[int], negativas: Optional[int]) -> str:
    if positivas is None or negativas is None:
        return "nao_avaliavel_componentes_insuficientes"
    if positivas >= 1 and negativas == 0:
        return "melanoma"
    if negativas == 1:
        return "suspeita"
    if positivas == 0 and negativas == 2:
        return "benigna"
    return "regra_nao_confirmada"  # (positivas==0,negativas==0) ou (positivas>=1,negativas==2)


_MENZIES_NEGATIVAS_SECTION_RE = re.compile(r"caracter[ií]sticas negativas", re.IGNORECASE)
# ACHADO REAL (Qwen3-VL/HAM_0000028, conferência dirigida 2026-11-26):
# além do estilo "Pontuação: **N**" (`_markdown_pontuacao_matches`),
# existe um SEGUNDO estilo real e recorrente para Menzies -- confirmado
# em 17/299 lesões do Qwen3-VL no subconjunto de 300 --, que nunca usa a
# palavra "Pontuação": "- Véu Azul-Branco: **Ausente** (0)" /
# "- Cor Única: **Presente** (1)". Tratado só para Menzies (único papel
# em que esse segundo estilo foi concretamente observado nesta
# conferência -- não estendido a ABCD/SPCL sem evidência real lá).
_MENZIES_STATUS_PAREN_RE = re.compile(r"\*\*(?:Ausente|Presente)\*\*\s*\((\d+(?:[.,]\d+)?)\)", re.IGNORECASE)


def _menzies_markdown_criterion_values(text: str) -> list[str]:
    """Usa o estilo que encontrar mais ocorrências no trecho dado --
    nunca soma os dois estilos juntos (evita duplicar contagem se, por
    acaso, os dois padrões coexistirem no mesmo texto)."""
    via_pontuacao = _markdown_pontuacao_matches(text)
    via_status_paren = [m.group(1) for m in _MENZIES_STATUS_PAREN_RE.finditer(text)]
    return via_pontuacao if len(via_pontuacao) >= len(via_status_paren) else via_status_paren


def _looks_like_menzies_markdown_prosa(text: str) -> bool:
    return bool(_MENZIES_NEGATIVAS_SECTION_RE.search(text)) and len(_menzies_markdown_criterion_values(text)) >= 9


def _extract_menzies_fields_markdown(text: str) -> tuple[dict[str, FieldExtraction], dict[str, FieldExtraction]]:
    """Extração posicional por SEÇÃO (não por contagem simples), ancorada
    em "Características Negativas" (literal do prompt, `agents.py:489`).
    Positivas = matches ANTES dessa âncora, na ordem do prompt
    (`agents.py:479-488`; os 7 primeiros mapeiam para os campos do
    schema -- os 2 últimos, "Vários pontos/saliências
    azul-acinzentados" e "Linhas ramificadas", não têm campo, ver
    `MENZIES_POSITIVE_FIELDS`). Negativas = matches DEPOIS da âncora, na
    ordem real do prompt (**Cor Única primeiro, Simetria depois** --
    `agents.py:490-491` -- ordem DIFERENTE da tupla `MENZIES_NEGATIVE_FIELDS`,
    que segue a ordem do schema Pydantic; mapeada aqui explicitamente,
    nunca pela ordem do schema)."""
    split = _MENZIES_NEGATIVAS_SECTION_RE.split(text, maxsplit=1)
    pos_extractions = {f: FieldExtraction(f, False, None, None, None, "campo_ausente") for f in MENZIES_POSITIVE_FIELDS}
    neg_extractions = {f: FieldExtraction(f, False, None, None, None, "campo_ausente") for f in MENZIES_NEGATIVE_FIELDS}
    if len(split) != 2:
        return pos_extractions, neg_extractions

    positivas_text, negativas_text = split
    pos_matches = _menzies_markdown_criterion_values(positivas_text)
    if len(pos_matches) >= len(MENZIES_POSITIVE_FIELDS):
        for i, f in enumerate(MENZIES_POSITIVE_FIELDS):
            raw_val = pos_matches[i]
            num = float(raw_val.replace(",", "."))
            pos_extractions[f] = FieldExtraction(f, True, raw_val, num, 0 <= num <= 1,
                                                  "ok" if 0 <= num <= 1 else "fora_do_dominio_prompt")

    neg_matches = _menzies_markdown_criterion_values(negativas_text)
    negativas_prompt_order = ("cor_unica", "simetria")  # ordem real do prompt, ver docstring
    if len(neg_matches) >= 2:
        for i, f in enumerate(negativas_prompt_order):
            raw_val = neg_matches[i]
            num = float(raw_val.replace(",", "."))
            neg_extractions[f] = FieldExtraction(f, True, raw_val, num, 0 <= num <= 1,
                                                  "ok" if 0 <= num <= 1 else "fora_do_dominio_prompt")
    return pos_extractions, neg_extractions


def analyze_menzies_record(raw_response_text: Optional[str]) -> Optional[MenziesAxisResult]:
    text, template_problem = preprocess_raw_text(raw_response_text)
    if text is None:
        return None

    tokens = tokenize_pydantic_repr(text)
    if tokens is not None:
        serialization = SERIALIZATION_PYDANTIC_REPR
        tmap = tokens_by_name(tokens)
        pos_tok = tmap.get("positivas")
        neg_tok = tmap.get("negativas")
        pos_map = tokens_by_name(tokenize_pydantic_repr(pos_tok.raw_value) or []) if pos_tok else {}
        neg_map = tokens_by_name(tokenize_pydantic_repr(neg_tok.raw_value) or []) if neg_tok else {}
        pos_extractions = {f: extract_numeric_field(pos_map, f, (0, 1)) for f in MENZIES_POSITIVE_FIELDS}
        neg_extractions = {f: extract_numeric_field(neg_map, f, (0, 1)) for f in MENZIES_NEGATIVE_FIELDS}
        explicacao_tok = tmap.get("explicacao")
        explicacao_text = explicacao_tok.raw_value if explicacao_tok else ""
    elif _looks_like_menzies_markdown_prosa(text):
        serialization = SERIALIZATION_MARKDOWN_PROSA
        pos_extractions, neg_extractions = _extract_menzies_fields_markdown(text)
        explicacao_text = text
    else:
        serialization = SERIALIZATION_NAO_RECONHECIDO
        pos_extractions = {f: FieldExtraction(f, False, None, None, None, "campo_ausente") for f in MENZIES_POSITIVE_FIELDS}
        neg_extractions = {f: FieldExtraction(f, False, None, None, None, "campo_ausente") for f in MENZIES_NEGATIVE_FIELDS}
        explicacao_text = ""

    pos_usable = [e.numeric_value for e in pos_extractions.values() if e.numeric_value is not None]
    neg_usable = [e.numeric_value for e in neg_extractions.values() if e.numeric_value is not None]
    positivas_count = int(sum(pos_usable)) if len(pos_usable) == len(MENZIES_POSITIVE_FIELDS) else None
    negativas_count = int(sum(neg_usable)) if len(neg_usable) == len(MENZIES_NEGATIVE_FIELDS) else None

    declared_label = "nao_extraivel"
    if explicacao_text:
        matches = _MENZIES_LABEL_RE.findall(explicacao_text)
        if matches:
            raw_label = matches[-1].lower()
            declared_label = "benigna" if raw_label.startswith("benign") else raw_label

    derived_label = _menzies_derived_classification(positivas_count, negativas_count)

    return MenziesAxisResult(serialization_format=serialization, positive_extractions=pos_extractions,
                              negative_extractions=neg_extractions, positivas_count=positivas_count,
                              negativas_presentes_count=negativas_count, derived_classification=derived_label,
                              declared_classification_text=declared_label)


# ---------------------------------------------------------------------------
# 5. SPCL -- Eixo 1 + 2 (pontuação ponderada 2/1, não contagem simples de
#    "sim") + Eixo 3.
# ---------------------------------------------------------------------------
_SPCL_WEIGHTS = {f: 2.0 for f in SPCL_MAJOR_FIELDS}
_SPCL_WEIGHTS.update({f: 1.0 for f in SPCL_MINOR_FIELDS})
_SPCL_LABEL_SUSPEITA_RE = re.compile(r"suspeita|necessidade de avalia[cç][aã]o cl[ií]nica", re.IGNORECASE)
_SPCL_LABEL_MENOR_RE = re.compile(r"menor probabilidade", re.IGNORECASE)


@dataclass
class SPCLAxisResult:
    serialization_format: str
    extractions: dict[str, FieldExtraction]
    recomputed_score: Optional[float]
    derived_classification: str
    declared_classification_text: str


def _spcl_derived_classification(score: Optional[float]) -> str:
    if score is None:
        return "nao_avaliavel_componentes_insuficientes"
    return "suspeita" if score >= SPCL_THRESHOLD_SUSPEITA else "menor_probabilidade"


_SPCL_ALL_FIELDS_PROMPT_ORDER = SPCL_MAJOR_FIELDS + SPCL_MINOR_FIELDS  # ordem do prompt = ordem do schema aqui


def _looks_like_spcl_markdown_prosa(text: str) -> bool:
    return len(_markdown_pontuacao_matches(text)) >= len(_SPCL_ALL_FIELDS_PROMPT_ORDER)


def _extract_spcl_fields_markdown(text: str) -> dict[str, FieldExtraction]:
    """Extração posicional, 7 critérios na ordem do prompt
    (`agents.py:557-568`: 3 maiores + 4 menores, mesma ordem de
    `SPCL_MAJOR_FIELDS + SPCL_MINOR_FIELDS`). Diferença importante em
    relação ao caminho Pydantic: aqui o modelo já escreve o valor
    PONDERADO por critério (ex. "Pontuação: 2" para um critério maior
    presente, não "Sim"/0-1 a ser multiplicado depois) -- confirmado no
    texto real (Qwen3-VL): "Padrão de pigmentação atípico... →
    **Pontuação: 2**". O domínio por campo aqui é {0, peso_do_campo},
    não {0,1}."""
    matches = _markdown_pontuacao_matches(text)
    extractions: dict[str, FieldExtraction] = {}
    for i, f in enumerate(_SPCL_ALL_FIELDS_PROMPT_ORDER):
        if i >= len(matches):
            extractions[f] = FieldExtraction(f, False, None, None, None, "campo_ausente")
            continue
        raw_val = matches[i]
        num = float(raw_val.replace(",", "."))
        weight = _SPCL_WEIGHTS[f]
        domain_ok = num in (0.0, weight)
        status = "ok" if domain_ok else "fora_do_dominio_prompt"
        extractions[f] = FieldExtraction(f, True, raw_val, num, domain_ok, status)
    return extractions


def analyze_spcl_record(raw_response_text: Optional[str]) -> Optional[SPCLAxisResult]:
    text, template_problem = preprocess_raw_text(raw_response_text)
    if text is None:
        return None
    all_fields = _SPCL_ALL_FIELDS_PROMPT_ORDER

    tokens = tokenize_pydantic_repr(text)
    if tokens is not None:
        serialization = SERIALIZATION_PYDANTIC_REPR
        tmap = tokens_by_name(tokens)
        extractions = {f: extract_sim_nao_field(tmap, f) for f in all_fields}
        # Caminho Pydantic: "Sim"/"Não" -> 0/1, peso aplicado na soma.
        usable = {f: e for f, e in extractions.items() if e.numeric_value is not None}
        recomputed = sum(_SPCL_WEIGHTS[f] * e.numeric_value for f, e in usable.items()) if len(usable) == len(all_fields) else None
        explicacao_tok = tmap.get("explicacao")
        explicacao_text = explicacao_tok.raw_value if explicacao_tok else ""
    elif _looks_like_spcl_markdown_prosa(text):
        serialization = SERIALIZATION_MARKDOWN_PROSA
        extractions = _extract_spcl_fields_markdown(text)
        # Caminho markdown: valor já é o ponto PONDERADO -- soma direta, sem reaplicar peso.
        usable = {f: e for f, e in extractions.items() if e.numeric_value is not None}
        recomputed = sum(e.numeric_value for e in usable.values()) if len(usable) == len(all_fields) else None
        explicacao_text = text
    else:
        serialization = SERIALIZATION_NAO_RECONHECIDO
        extractions = {f: FieldExtraction(f, False, None, None, None, "campo_ausente") for f in all_fields}
        recomputed = None
        explicacao_text = ""

    declared_label = "nao_extraivel"
    if explicacao_text:
        if _SPCL_LABEL_SUSPEITA_RE.search(explicacao_text):
            declared_label = "suspeita"
        elif _SPCL_LABEL_MENOR_RE.search(explicacao_text):
            declared_label = "menor_probabilidade"

    derived_label = _spcl_derived_classification(recomputed)
    return SPCLAxisResult(serialization_format=serialization, extractions=extractions,
                           recomputed_score=recomputed, derived_classification=derived_label,
                           declared_classification_text=declared_label)


# ---------------------------------------------------------------------------
# 6. Eixo 4 -- normalização de "sentido" para comparação entre métodos de
#    vocabulários distintos. ESTA NORMALIZAÇÃO É UMA DEFINIÇÃO ANALÍTICA
#    NOVA, feita DEPOIS da coleta para permitir a tabela de concordância
#    pedida -- não é um vocabulário pré-existente no código do pipeline.
#    SPCL nunca recebe "positivo" (o protocolo só tem 2 níveis -- ver §5).
# ---------------------------------------------------------------------------
SENTIDO_POSITIVO = "positivo"
SENTIDO_INTERMEDIARIO = "intermediario"
SENTIDO_NEGATIVO = "negativo"
SENTIDO_NAO_EXTRAIVEL = "nao_extraivel"

_ABCD_SENTIDO = {"benigna": SENTIDO_NEGATIVO, "suspeita": SENTIDO_INTERMEDIARIO, "maligna": SENTIDO_POSITIVO}
_MENZIES_SENTIDO = {"benigna": SENTIDO_NEGATIVO, "suspeita": SENTIDO_INTERMEDIARIO, "melanoma": SENTIDO_POSITIVO}
_SPCL_SENTIDO = {"menor_probabilidade": SENTIDO_NEGATIVO, "suspeita": SENTIDO_INTERMEDIARIO}
_SUMARIZADOR_SENTIDO = {
    "nao_melanoma": SENTIDO_NEGATIVO, "indeterminado": SENTIDO_INTERMEDIARIO, "melanoma": SENTIDO_POSITIVO,
}


def abcd_sentido(derived_classification: str) -> str:
    return _ABCD_SENTIDO.get(derived_classification, SENTIDO_NAO_EXTRAIVEL)


def menzies_sentido(derived_classification: str) -> str:
    return _MENZIES_SENTIDO.get(derived_classification, SENTIDO_NAO_EXTRAIVEL)


def spcl_sentido(derived_classification: str) -> str:
    return _SPCL_SENTIDO.get(derived_classification, SENTIDO_NAO_EXTRAIVEL)


def sumarizador_sentido(decisao_oficial: str) -> str:
    return _SUMARIZADOR_SENTIDO.get(decisao_oficial, SENTIDO_NAO_EXTRAIVEL)


def concordance_pattern(abcd_s: str, menzies_s: str, spcl_s: str) -> str:
    """Padrão dos 3 métodos (nunca inclui o sumarizador -- a relação com
    o sumarizador é reportada separadamente, nunca colapsada na mesma
    categoria, por instrução explícita do pesquisador)."""
    sentidos = (abcd_s, menzies_s, spcl_s)
    if SENTIDO_NAO_EXTRAIVEL in sentidos:
        return "classificacao_nao_extraivel_parcial"
    unique = set(sentidos)
    if len(unique) == 1:
        only = next(iter(unique))
        return "unanimidade_binaria" if only in (SENTIDO_POSITIVO, SENTIDO_NEGATIVO) else "unanimidade_intermediaria"
    if SENTIDO_INTERMEDIARIO in unique:
        return "presenca_categoria_intermediaria"
    return "divergente"


# ---------------------------------------------------------------------------
# 7. Eixo 2/3 oficial do sumarizador -- SEM fallback para
#    classified_status/v2, por instrução explícita (preservado aqui como
#    leitura direta de campos já calculados pelo pipeline, nunca
#    reprocessamento de prosa).
# ---------------------------------------------------------------------------
SUMARIZADOR_DECISAO_CONTRATO_INVALIDO = "contrato_ausente_ou_invalido"


def resolve_sumarizador_decisao_oficial(decision_status: Optional[str], decisao_final: Optional[str]) -> tuple[str, str]:
    """Devolve ``(decisao_oficial, detalhe)``. ``decisao_oficial`` é
    SEMPRE um de {melanoma,nao_melanoma,indeterminado,
    contrato_ausente_ou_invalido} -- nunca derivado de
    classified_status/classified_status_v2 (instrução explícita do
    pesquisador: "não use como fallback"). ``detalhe`` preserva o
    ``decision_status`` real para auditoria."""
    if decision_status == "ok" and decisao_final in ("melanoma", "nao_melanoma", "indeterminado"):
        return decisao_final, decision_status or ""
    return SUMARIZADOR_DECISAO_CONTRATO_INVALIDO, decision_status or "desconhecido"
