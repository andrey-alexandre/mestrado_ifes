# 40 — Verificação de disponibilidade pública dos manifestos e identificadores de amostra

Tarefa de leitura/verificação (2026-11-27). Nenhum arquivo alterado, nenhum dado publicado, nenhuma inferência, nenhum commit/push feito. Verificação de acesso público feita via requisições HTTP anônimas (sem usar credenciais git/SSH configuradas nesta máquina) a `github.com`/`raw.githubusercontent.com`.

## 1. Disponibilidade pública real

- `https://github.com/andrey-alexandre/mestrado_ifes` responde **200, sem muro de login, com o selo "Public"** — confirmado por requisição anônima.
- **A página inicial do repositório mostra o branch `main` por padrão** (15 commits, só `config/`, `scripts/`, `src/`, `requirements.txt`, `README.md`). `README.md` em `main` contém só o título `# mestrado_ifes` — **nenhuma instrução aponta para `feature/inspection`**.
- **Os artefatos referenciados neste documento estão todos em `feature/inspection`**, não em `main`. Confirmado via leitura anônima de `raw.githubusercontent.com/.../feature/inspection/...` (200 em todos os arquivos testados) e via `https://github.com/andrey-alexandre/mestrado_ifes/commits/feature/inspection`, cujo commit mais recente exibido publicamente é `a8efda3` ("Resultados do GradCam").
- **Distinção disco/local-git/remoto, verificada por arquivo** (seção 2–3 abaixo): os três manifestos e o registro de congelamento estão nas três camadas (disco, commit local, `origin/feature/inspection` remoto) com conteúdo idêntico. A revisão qualitativa (331 arquivos) está no disco e em commits locais, mas **ainda não publicada** no remoto — commit público mais recente (`a8efda3`) é 10 commits **anterior** ao `HEAD` local (`ce3cb38`); os 10 commits não publicados cobrem a revisão qualitativa completa e a conferência humana do Grad-CAM, não os manifestos (esses são de commits muito mais antigos, já publicados).
- Nenhum push foi feito para corrigir isso — só relatado.

## 2. Manifesto principal (3.000 lesões)

| Verificação | Resultado |
|---|---|
| Caminho/versão usada no fechamento | `experiments/sampling/sample_manifest.csv`, SHA-256 `32bbd1b318dccca048abeb25de64e6b1f2db6184d589286606a73271d6392799` (registrado em `docs/reconstruction/10_frozen_sample_registry.md`, aprovação 2026-11-07) |
| Disponível no remoto público | **Sim** — `raw.githubusercontent.com/andrey-alexandre/mestrado_ifes/feature/inspection/experiments/sampling/sample_manifest.csv` → 200, conteúdo lido coincide com o início do arquivo local |
| Hash do blob remoto vs. disco local | **Idênticos byte a byte**: `git show origin/feature/inspection:...` produz SHA-256 `32bbd1b3...` — exatamente igual ao disco e ao registrado |
| Linhas / lesões distintas / imagens distintas | 3.000 linhas de dados (+ cabeçalho) = 3.000 `lesion_id` distintos = 3.000 `image_id` distintos (já verificado nos 4 critérios do registro de congelamento, não recalculado aqui) |
| Colunas | `lesion_id, image_id, dx, binary_target` |
| Informação para localizar a imagem na base original | **Parcial**: o `image_id` corresponde ao nome do arquivo original do HAM10000 (`<image_id>.jpg`) **por convenção do código** (`scripts/run_cnn_s0_ham10000_eval.py` e outros constroem `images_dir / f"{image_id}.jpg"`) — essa convenção não está documentada dentro do próprio CSV nem em texto explicativo junto a ele. |
| Diferença de hash por fim de linha | **Não se aplica a este arquivo** — hash idêntico em bytes, sem nenhuma diferença de CRLF/LF (confirmado: tamanho e SHA-256 idênticos entre disco e blob remoto). |

## 3. Subconjunto complementar (300 lesões)

| Verificação | Resultado |
|---|---|
| Caminho | `experiments/multiagent/local_300_s2_subset/local_300_s2_subset_manifest.csv`; registro de seleção em `local_300_s2_subset_registry.json` (seed `20261118`, `target_n=300`, cotas por maior resto/Hamilton) |
| Disponível no remoto público | **Sim**, os dois arquivos — confirmado por leitura HTTP anônima (200) do manifesto e do registro; `seed`/`target_n` lidos do JSON remoto coincidem com o disco |
| Hash | Manifesto: idêntico byte a byte entre disco e `origin/feature/inspection` (`b0378aab...`) |
| 300 lesões únicas | Confirmado: 300 `lesion_id` distintos, 300 `image_id` distintos |
| Inclusão no manifesto principal | Confirmado: as 300 `lesion_id` existem todas no manifesto de 3.000 |
| Mesma imagem representativa | Confirmado: para as 300 lesões, o `image_id` do subconjunto é idêntico ao `image_id` do manifesto principal para o mesmo `lesion_id` (join verificado, 0 divergências) |
| Composição | akiec 9, bcc 13, bkl 29, df 3, mel 25, nv 217, vasc 4 — binário: **25 melanoma / 275 não-melanoma** |
| Caso com S2 indisponível permanece no manifesto | Confirmado: `HAM_0004545` (`ISIC_0025985`, bkl, não-melanoma) está presente nas 300 linhas do manifesto — a indisponibilidade de S2 é um status de *execução* (ver seção 4), não uma exclusão do manifesto/subconjunto. |

## 4. Manifesto das condições visuais (S0/S1/S2)

| Verificação | Resultado |
|---|---|
| Disponível publicamente | **Sim** — `experiments/multiagent/s0_s1_s2_preparation_manifest.csv`, 200 via `raw.githubusercontent.com`, conteúdo idêntico (hash de blob = hash local, `2ee82ef3...`) |
| Campos | `lesion_id, image_id, dx, binary_target, duplicate_lesion_id, duplicate_image_id, status_s0, reason_s0, path_s0, status_s1, reason_s1, path_s1, status_s2, reason_s2, path_s2` |
| Caminhos usáveis por terceiros | **Não.** As colunas `path_s0/s1/s2` contêm caminhos absolutos da máquina do pesquisador (ex.: `/Users/andrey.basilio/Projetos/master/mestrado_ifes/experiments/multiagent/s0_s1_s2_images/s0/ISIC_0024579_s0.png`) — inúteis para reabrir um arquivo específico fora dessa máquina. Isso não impede a reconstrução (o script público recalcula os caminhos localmente), mas é uma imprecisão a corrigir ou anotar no apêndice. |
| Scripts/instruções públicos para reconstrução | `scripts/run_s0_s1_s2_preparation.py` está público e versionado (commit `a4ed84e`, confirmado ancestral de `origin/feature/inspection`) — recalcula S0/S1/S2 a partir da imagem original + máscaras. |
| Dependências a obter separadamente | (a) imagens originais do HAM10000 (dataset de terceiros, não está no repositório); (b) máscara de referência Tschandl (parte do HAM10000 original); (c) o checkpoint final de segmentação (DeepLabV3+-ResNet34, SHA-256 `d15b712895f...` registrado em doc, **mas o arquivo `.pt` não está versionado em nenhum commit** — confirmado: zero arquivos `.pt` em todo o histórico do repositório). Só 5 imagens-exemplo ilustrativas de S0/S1/S2 estão no repositório (`experiments/multiagent/s0_s1_s2_images/examples/`), não o conjunto completo de 3.000×3 condições. |

Não executei a reconstrução nem validei novamente as imagens, conforme pedido.

## 5. Localização e referência estável

| Artefato | Link (branch) | Commit confirmado | Permalink (commit fixo) |
|---|---|---|---|
| Manifesto 3.000 | `github.com/andrey-alexandre/mestrado_ifes/blob/feature/inspection/experiments/sampling/sample_manifest.csv` | `a8efda3d6c0d1993bc8eddd18850eccaeaae2850` | `.../blob/a8efda3d6c0d1993bc8eddd18850eccaeaae2850/experiments/sampling/sample_manifest.csv` |
| Registro de congelamento (hash) | idem, `docs/reconstruction/10_frozen_sample_registry.md` | idem | `.../blob/a8efda3.../docs/reconstruction/10_frozen_sample_registry.md` |
| Subconjunto 300 + registro de seleção | idem, `experiments/multiagent/local_300_s2_subset/` | idem | `.../blob/a8efda3.../experiments/multiagent/local_300_s2_subset/local_300_s2_subset_manifest.csv` |
| Manifesto S0/S1/S2 | idem, `experiments/multiagent/s0_s1_s2_preparation_manifest.csv` | idem | `.../blob/a8efda3.../experiments/multiagent/s0_s1_s2_preparation_manifest.csv` |
| Script de reconstrução S0/S1/S2 | idem, `scripts/run_s0_s1_s2_preparation.py` | idem | `.../blob/a8efda3.../scripts/run_s0_s1_s2_preparation.py` |

**Um permalink de commit do GitHub fixa o CONTEÚDO (o SHA-256 do blob não muda), mas não é um depósito arquivístico com DOI.** O repositório pode ser tornado privado, excluído ou ter seu histórico reescrito pelo proprietário sem aviso a terceiros — nenhuma garantia de preservação de longo prazo existe aqui. Nenhum DOI (Zenodo, Software Heritage, ou similar) foi registrado para este repositório, até onde verificado nesta sessão.

## A. Quadro consolidado

| Artefato | Caminho | Status | Conteúdo identificador | Contagens verificadas | Link e commit | Limitação |
|---|---|---|---|---|---|---|
| Manifesto 3.000 | `experiments/sampling/sample_manifest.csv` | Disco = commit local = remoto público (idênticos) | `lesion_id,image_id,dx,binary_target` | 3.000 lesões/imagens distintas | `a8efda3` (permalink acima) | `image_id`→nome de arquivo é convenção de código, não documentada no CSV |
| Registro de congelamento | `docs/reconstruction/10_frozen_sample_registry.md` | Disco = commit local = remoto público (conteúdo idêntico; difere só CRLF/LF, ver nota) | SHA-256 do manifesto | — | `a8efda3` | Nenhuma além da normal de checkout Windows/Unix |
| Subconjunto 300 + registro de seleção | `experiments/multiagent/local_300_s2_subset/{local_300_s2_subset_manifest.csv,local_300_s2_subset_registry.json}` | Disco = commit local = remoto público | `lesion_id,image_id,dx,binary_target` + seed/cotas | 300 lesões/imagens distintas, 25 mel/275 não-mel, todas ⊂ manifesto 3.000, mesma imagem representativa | `a8efda3` | Nenhuma |
| Manifesto S0/S1/S2 | `experiments/multiagent/s0_s1_s2_preparation_manifest.csv` | Disco = commit local = remoto público | idem + status/reason/path por condição | 3.000 linhas | `a8efda3` | Colunas `path_*` são caminhos locais do Mac do pesquisador, inúteis para terceiros |
| Script de reconstrução S0/S1/S2 | `scripts/run_s0_s1_s2_preparation.py` | Commit local = remoto público | — | — | `a8efda3` | Depende de imagem HAM10000 original + checkpoint de segmentação, nenhum dos dois no repositório |
| Checkpoints (CNN, segmentação) | `experiments/cnn_baseline/training/`, checkpoint final de segmentação | **Só local** (0 arquivos `.pt` em todo o histórico git) | SHA-256 registrado em doc (não o binário) | — | não aplicável | Hash serve para VERIFICAR um peso obtido por outro canal, não para OBTÊ-LO pelo repositório |
| Imagens HAM10000 originais | — | Externas (dataset de terceiros) | — | — | não aplicável | Não fazem parte do repositório em nenhuma camada |
| Revisão qualitativa (331 arquivos) | `experiments/evaluation/qualitative_review/` | Disco = commit local; **remoto público ainda não** | — | — | pendente (10 commits atrás de `HEAD` local) | Não publicado até esta verificação |
| Grad-CAM (164/170 arquivos) | `experiments/evaluation/gradcam/` | Disco = commit local = remoto público | — | — | `a8efda3` ("Resultados do GradCam") | 6 arquivos auxiliares não versionados (não investigado quais) |
| Análise quantitativa final (v2 Wilson) | `experiments/evaluation/final_quantitative_analysis_v2_wilson/` | **Só local, 0 arquivos versionados** | — | — | não aplicável | Fora do escopo desta verificação (manifestos), citado só como limitação lateral |

## B. Resposta objetiva

**Um leitor externo consegue identificar exatamente quais lesões e imagens compõem as amostras de 3.000 e 300 casos? Sim, para a identificação — não para obter as imagens em si.**

Qualquer pessoa, sem login, pode baixar os dois manifestos públicos (`sample_manifest.csv`, `local_300_s2_subset_manifest.csv`) e reconstruir, sem ambiguidade, a lista exata de 3.000 e de 300 `lesion_id`/`image_id`/categoria diagnóstica/classe binária usada no fechamento do protocolo — o conteúdo foi verificado byte-idêntico ao usado (hash SHA-256 registrado bate com o blob público). O que o repositório **não** entrega, exigindo obtenção separada: as imagens do HAM10000 propriamente ditas (dataset de terceiros — o `image_id` só funciona como nome de arquivo por convenção do código, não documentada no CSV); os pesos dos modelos (só o SHA-256 está público, não o binário); e o conjunto completo das imagens compostas S0/S1/S2 (só 5 exemplos ilustrativos estão no repositório — a reconstrução das 3.000×3 exige rodar o script público, que por sua vez exige a imagem original e o checkpoint de segmentação, nenhum dos dois disponível pelo repositório).

## C. Parágrafo sugerido (Apêndice A)

> O código de implementação e os manifestos que identificam as amostras de 3.000 e de 300 lesões estão publicamente disponíveis, sem autenticação, no branch `feature/inspection` do repositório `github.com/andrey-alexandre/mestrado_ifes` (commit `a8efda3`). Os manifestos (`experiments/sampling/sample_manifest.csv` e `experiments/multiagent/local_300_s2_subset/local_300_s2_subset_manifest.csv`) contêm o identificador de lesão, o identificador de imagem e a categoria diagnóstica de cada caso, e seu conteúdo foi verificado como idêntico, por hash SHA-256, ao efetivamente usado no fechamento do protocolo. As imagens originais do HAM10000, os pesos dos modelos treinados e o conjunto completo das imagens compostas por condição (S0/S1/S2) não acompanham o repositório — as primeiras por serem um conjunto de dados de terceiros, os pesos e as imagens compostas por tamanho; sua obtenção ou reconstrução depende de fontes externas e dos scripts públicos de preparação, documentados no próprio repositório.

## D. Pendências reais confirmadas (nada ampliado além disto)

1. `README.md` do branch padrão (`main`) não orienta o leitor para `feature/inspection`, onde os artefatos de fato usados estão — um leitor que siga só a página inicial não encontra nada útil.
2. A versão pública mais recente (`a8efda3`, "Resultados do GradCam") está 10 commits atrás do estado de trabalho local — a revisão qualitativa completa (331 arquivos) ainda não foi publicada.
3. As colunas `path_s0/s1/s2` do manifesto de condições visuais contêm caminhos absolutos da máquina do pesquisador, não utilizáveis por terceiros (não impede reconstrução, mas é impreciso deixar como está se citado no apêndice).
4. Nenhum depósito com DOI existe para este repositório — só GitHub; um permalink de commit não é garantia de preservação permanente.
5. Checkpoints de modelo (CNN, segmentação) não estão no repositório em nenhuma forma — só seus hashes SHA-256 (úteis para verificação de integridade de um peso obtido por outro canal, não para obtenção).
