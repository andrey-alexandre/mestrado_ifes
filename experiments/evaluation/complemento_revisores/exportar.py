"""Exporta descrições e transcreve resultados existentes da análise oficial v2."""
import csv
import sys
from collections import Counter
from decimal import Decimal
from io import StringIO
from pathlib import Path


PASTA = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA.parents[2]))

from scripts import run_final_quantitative_analysis_v2_wilson as oficial
from src.evaluation.stage6_operational_status import ALL_OPERATIONAL_STATUSES


FECHAMENTO = oficial.OUTPUT_DIR
ESTRATOS = {3000: (92, 131, 292, 29, 247, 2170, 39), 300: (9, 13, 29, 3, 25, 217, 4)}
DX = ('akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc')
CLASSES = ('melanoma', 'nao_melanoma')


def conferir(condicao, mensagem):
    if not condicao:
        raise ValueError(mensagem)


def ler_csv(nome):
    with (FECHAMENTO / nome).open(encoding='utf-8-sig', newline='') as arquivo:
        return list(csv.DictReader(arquivo))


def indexar(linhas, chave):
    indice = {linha[chave]: linha for linha in linhas}
    conferir(len(indice) == len(linhas), f'Chave duplicada: {chave}')
    return indice


def carregar_configuracoes():
    principal = oficial.load_manifest_rows(oficial.MANIFEST_3000)
    subconjunto = oficial.load_manifest_rows(oficial.MANIFEST_300)
    for manifesto in (principal, subconjunto):
        n = len(manifesto)
        indexar(manifesto, 'lesion_id')
        indexar(manifesto, 'image_id')
        conferir(Counter(r['dx'] for r in manifesto) == dict(zip(DX, ESTRATOS[n])),
                 f'Cotas diagnósticas divergentes no manifesto de {n}')
        conferir(all(r['binary_target'] == ('melanoma' if r['dx'] == 'mel' else 'nao_melanoma')
                     for r in manifesto),
                 f'Classe binária divergente no manifesto de {n}')
    por_lesao = indexar(principal, 'lesion_id')
    conferir(all(por_lesao.get(r['lesion_id']) == r for r in subconjunto),
             'O manifesto complementar deve preservar as linhas do manifesto principal')

    for fonte in (oficial.GEMINI_REPROCESSED, oficial.MEDGEMMA_HISTORICAL_CALL_LOG):
        conferir(fonte.is_file(), f'Fonte reconciliada obrigatória ausente: {fonte}')
    s2 = oficial.load_s2_availability(oficial.S0_S1_S2_MANIFEST)
    gemini, selecao_gemini = oficial.build_configs_for_vlm(
        'Gemini', oficial.GEMINI_MODEL, oficial.GEMINI_CALL_LOG, oficial.GEMINI_REPROCESSED,
        principal, '3000', s2, ('s0', 's1', 's2'), True, None,
    )
    gpt, _ = oficial.build_configs_for_vlm(
        'GPT', oficial.GPT_MODEL, oficial.GPT_CALL_LOG, None,
        principal, '3000', s2, ('s0', 's1', 's2'), True, len(selecao_gemini.record_by_key),
    )
    medgemma, _ = oficial.build_configs_for_vlm(
        'MedGemma', oficial.MEDGEMMA_MODEL, oficial.MEDGEMMA_CALL_LOG, None,
        subconjunto, '300', s2, ('s2',), False, None,
        extra_call_log_paths=(oficial.MEDGEMMA_HISTORICAL_CALL_LOG,),
    )
    qwen, _ = oficial.build_configs_for_vlm(
        'Qwen3-VL', oficial.QWEN_MODEL, oficial.QWEN_CALL_LOG, None,
        subconjunto, '300', s2, ('s2',), False, None,
    )
    configs = {'CNN S0 (3000)': oficial.build_cnn_config('CNN S0', '3000', principal, oficial.CNN_S0_SCORES)}
    configs.update(gemini)
    configs.update(gpt)
    configs['CNN S0 (300)'] = oficial.build_cnn_config('CNN S0', '300', subconjunto, oficial.CNN_S0_SCORES)
    for modelo, grupo in (('Gemini', gemini), ('GPT', gpt)):
        origem = f'{modelo} multiagente S2'
        destino = f'{origem} (300)'
        configs[destino] = oficial.restrict_configuration_to_subset(grupo[origem], destino, subconjunto)
    configs.update(qwen)
    configs.update(medgemma)
    return configs


def distribuicao(configs):
    oper = indexar(ler_csv('tabela_operacional.csv'), 'sistema_condicao')
    matrizes = indexar(ler_csv('matrizes_confusao.csv'), 'sistema_condicao')
    conferir(configs.keys() == oper.keys() == matrizes.keys(), 'Escopo divergente do fechamento oficial')
    linhas = []
    for nome, config in configs.items():
        n = int(config.universe)
        real = oficial.real_by_lesion_from_manifest(config.manifest_rows)
        status = config.operational_status_by_lesion
        conferir(not config.is_provisional and real.keys() == status.keys(), f'{nome}: universo incompleto')
        conferir(set(status.values()) <= set(ALL_OPERATIONAL_STATUSES), f'{nome}: categoria inesperada')
        contagens = Counter((classe, status[lesao]) for lesao, classe in real.items())
        totais = Counter(real.values())
        n_mel = ESTRATOS[n][DX.index('mel')]
        conferir(totais == dict(zip(CLASSES, (n_mel, n - n_mel))), f'{nome}: denominadores divergentes')
        conferir(n == int(oper[nome]['total_manifesto']) == int(oper[nome]['soma_checagem']),
                 f'{nome}: total operacional divergente')
        for categoria in ALL_OPERATIONAL_STATUSES:
            conferir(sum(contagens[c, categoria] for c in CLASSES) == int(oper[nome][categoria]),
                     f'{nome}: margem operacional divergente para {categoria}')
        mel, nao_mel = CLASSES
        matriz = dict(tp=contagens[mel, 'positivo'], fn=contagens[mel, 'negativo'],
                      fp=contagens[nao_mel, 'positivo'], tn=contagens[nao_mel, 'negativo'])
        matriz['n_binary'] = sum(matriz.values())
        conferir(all(v == int(matrizes[nome][k]) for k, v in matriz.items()),
                 f'{nome}: divergência na matriz de confusão')
        for classe in CLASSES:
            total = totais[classe]
            conferir(sum(contagens[classe, c] for c in ALL_OPERATIONAL_STATUSES) == total,
                     f'{nome}: soma das categorias difere do total da classe {classe}')
            linha = {'manifesto_n': n, 'sistema_condicao': nome, 'classe_real': classe, 'classe_n': total}
            for categoria in ALL_OPERATIONAL_STATUSES:
                qtd = contagens[classe, categoria]
                linha[f'{categoria}_n'] = qtd
                linha[f'{categoria}_pct'] = percentual(qtd, total)
            binarios = contagens[classe, 'positivo'] + contagens[classe, 'negativo']
            linha['cobertura_binaria_pct'] = percentual(binarios, total)
            linha['melanomas_classificados_explicitamente_como_melanoma_pct'] = (
                percentual(matriz['tp'], total) if classe == mel else '')
            linha['nao_melanomas_classificados_explicitamente_como_nao_melanoma_pct'] = (
                percentual(matriz['tn'], total) if classe == nao_mel else '')
            linhas.append(linha)
    return linhas


def percentual(n, total):
    return format(Decimal(100 * n) / Decimal(total), '.10f')


METRICAS = {
    'coverage_binary': 'Cobertura binária', 'accuracy_over_total': 'Acertos sobre o total',
    'accuracy': 'Acurácia', 'precision': 'Precisão', 'sensitivity': 'Sensibilidade',
    'specificity': 'Especificidade', 'f1': 'F1',
}


def conferencia():
    pares = ler_csv('tabela_pareada_suplementar.csv')
    linhas = []
    for par in pares:
        analise = int(par['analise'].split()[1])
        primeiro, segundo = (par[k] for k in ('primeiro_sistema', 'segundo_sistema'))
        modelo = primeiro.split()[0]
        if analise == 3:
            itens = [('coverage_binary', f'A cobertura diminuiu em S1−S0 para {modelo}.')]
        elif analise == 4:
            itens = [('coverage_binary', f'A cobertura diminuiu em S2−S0 para {modelo}.'),
                     ('accuracy_over_total', f'Os acertos sobre o total diminuíram em S2−S0 para {modelo}.')]
        elif analise == 6:
            itens = [(m, 'Contrastes da Análise 6 e denominadores das interseções.') for m in METRICAS]
        elif analise == 1 and modelo == 'Gemini':
            itens = [('sensitivity', 'CNN−Gemini em 3.000: o IC da sensibilidade inclui zero.')]
        else:
            continue
        for metrica, afirmacao in itens:
            inverter = analise == 1
            if analise == 6:
                if primeiro.startswith('CNN') and segundo.startswith('Gemini') and metrica == 'sensitivity':
                    afirmacao = 'A síntese da Análise 6 omite a diferença de sensibilidade entre CNN e Gemini.'
                if primeiro.startswith('Gemini') and segundo.startswith('GPT') and metrica in (
                    'accuracy', 'precision', 'specificity', 'f1',
                ):
                    afirmacao = 'A síntese da Análise 6 omite quatro diferenças condicionais favoráveis ao Gemini frente ao GPT.'
            delta, baixo, alto = [par[f'diff_{metrica}{sufixo}_pp'] for sufixo in ('', '_ci_low', '_ci_high')]
            if inverter:
                delta, baixo, alto = (str(Decimal(v).copy_negate()) for v in (delta, alto, baixo))
            conferir(bool(baixo) == bool(alto) == (par[f'diff_{metrica}_ci_reported'] == 'True'),
                     f'Limites incompatíveis com o status do IC: {primeiro} − {segundo}, {metrica}')
            if not baixo:
                leitura = 'IC não reportado'
            elif Decimal(baixo) == Decimal(alto) == 0:
                leitura = 'IC degenerado em zero'
            elif Decimal(baixo) > 0 or Decimal(alto) < 0:
                leitura = 'IC exclui zero'
            else:
                leitura = 'IC inclui zero'
            if analise in (3, 4) and leitura == 'IC inclui zero':
                leitura = 'Queda pontual. IC inclui zero.'
            linhas.append(dict(
                analise=analise, manifesto_n=300 if analise == 6 else 3000,
                contraste=f'{segundo} − {primeiro}' if inverter else f'{primeiro} − {segundo}',
                metrica=METRICAS[metrica], afirmacao=afirmacao, delta_pp=delta,
                ic95_inf_pp=baixo, ic95_sup_pp=alto, leitura=leitura,
                replicas_validas=par[f'diff_{metrica}_n_valid_replicas'],
                intersecao_n=par['n_intersecao'], intersecao_melanomas_n=par['n_melanoma_intersecao'],
                intersecao_nao_melanomas_n=par['n_nao_melanoma_intersecao'],
                base_metrica='manifesto' if metrica in ('coverage_binary', 'accuracy_over_total') else 'intersecao',
            ))
    conferir(Counter(r['analise'] for r in linhas) == {1: 1, 3: 2, 4: 4, 6: 70},
             'Escopo inesperado no CSV de resultados pareados')
    for r in linhas:
        conferir(int(r['intersecao_n']) == int(r['intersecao_melanomas_n']) + int(r['intersecao_nao_melanomas_n']),
                 f"Interseção inconsistente: {r['contraste']}")
    return linhas


def csv_texto(linhas):
    arquivo = StringIO(newline='')
    writer = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
    writer.writeheader()
    writer.writerows(linhas)
    return arquivo.getvalue()


def tex_texto(cabecalho, linhas, formato):
    def linha_tex(celulas):
        texto = [str(v).replace('_', r'\_').replace('%', r'\%').replace('−', r'\ensuremath{-}')
                 for v in celulas]
        return ' & '.join(texto) + r' \\'

    return '\n'.join([
        r'\begingroup\small', rf'\begin{{longtable}}{{{formato}}}', r'\hline', linha_tex(cabecalho), r'\hline',
        r'\endfirsthead', r'\hline', linha_tex(cabecalho), r'\hline', r'\endhead',
        *(linha_tex(linha) for linha in linhas), r'\hline', r'\end{longtable}', r'\endgroup', '',
    ])


def linhas_distribuicao_tex(r):
    identificacao = (r['sistema_condicao'], r['classe_real'], r['classe_n'])
    for categoria in ALL_OPERATIONAL_STATUSES:
        yield (*identificacao, categoria, f"{r[f'{categoria}_n']} ({r[f'{categoria}_pct']}%)")
    yield (*identificacao, 'Cobertura binária', f"{r['cobertura_binaria_pct']}%")
    if r['classe_real'] == 'melanoma':
        indicador = 'Melanomas do manifesto classificados explicitamente como melanoma'
        valor = r['melanomas_classificados_explicitamente_como_melanoma_pct']
    else:
        indicador = 'Não melanomas do manifesto classificados explicitamente como não melanoma'
        valor = r['nao_melanomas_classificados_explicitamente_como_nao_melanoma_pct']
    yield (*identificacao, indicador, f'{valor}%')


def main():
    a = distribuicao(carregar_configuracoes())
    b = conferencia()
    saidas = {'distribuicao_por_classe.csv': csv_texto(a), 'conferencia.csv': csv_texto(b)}
    for n in ESTRATOS:
        saidas[f'distribuicao_{n}.tex'] = tex_texto(
            ('Sistema e condição', 'Classe real', 'N', 'Categoria ou indicador', 'Contagem (%) ou %'),
            (linha for r in a if r['manifesto_n'] == n for linha in linhas_distribuicao_tex(r)),
            'p{3cm}lrp{4cm}p{3cm}',
        )
    saidas['conferencia.tex'] = tex_texto(
        ('Análise e contraste', 'Métrica e base', 'N (mel/não mel)', 'Delta e IC95% (pp)', 'Afirmação e conferência'),
        ((f"{r['analise']}. {r['contraste']}", f"{r['metrica']} ({r['base_metrica']})",
          f"{r['intersecao_n']} ({r['intersecao_melanomas_n']}/{r['intersecao_nao_melanomas_n']})",
          f"{r['delta_pp']} [{r['ic95_inf_pp']}; {r['ic95_sup_pp']}]" if r['ic95_inf_pp'] else r['delta_pp'],
          f"{r['afirmacao']} {r['leitura']}.") for r in b), 'p{2.9cm}p{2.5cm}p{1.4cm}p{3.4cm}p{3.4cm}',
    )
    destino = PASTA / 'tabelas'
    destino.mkdir(exist_ok=False)
    for nome, conteudo in saidas.items():
        (destino / nome).write_text(conteudo, encoding='utf-8', newline='')
    print(f'Exportadas {len(a)} linhas de distribuição e {len(b)} linhas de conferência em {destino}.')


if __name__ == '__main__':
    main()
