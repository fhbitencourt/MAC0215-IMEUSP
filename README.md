# MAC0215-IMEUSP

Esse repositório foi criado com intúido de reportar e tornar de fácil acesso o desenvolvimento da iniciação científica em Análise da Predição de Carga Computacional em Ambientes de Computação de Borda Utilizando Aprendizado Federado para Redes 6G.

## Histórico de Estudos e Carga Horária

O registro abaixo consolida as atividades desenvolvidas entre agosto e novembro de 2026 para a disciplina MAC0215 (IME-USP), no âmbito do NetSys Lab, estruturando a descrição mensal a partir dos *handoff notes* do projeto e incorporando o curso certificado pela PUCPR + CPQD (`32h`) na revisão bibliográfica e nos estudos complementares.

### Resumo Geral de Horas

| Mês | Atividades Realizadas | Horas no Mês | Acumulado |
| :--- | :--- | :---: | :---: |
| Agosto | Revisão Bibliográfica (`12h`) + Estudo e Configuração do Ambiente de Simulação (`10h`) + Curso certificado pela PUCPR + CPQD (`32h`) | 54h | 54h |
| Setembro | Modelagem do Cenário Experimental (`18h`) + Implementação do Modelo (`10h`) | 28h | 82h |
| Outubro | Implementação do Modelo (`8h`) + Validação e Testes (`12h`) + Execução dos Experimentos (`5h`) | 25h | 107h |
| Novembro | Execução dos Experimentos (`9h`) + Processamento e Análise dos Resultados (`16h`) | 25h | 132h |
| Total Geral | Agosto a Novembro de 2026 | — | 132h |

---

### Relatórios Mensais (Baseados nos Handoff Notes)

<details>
<summary><strong>Agosto — Revisão Bibliográfica, Estudos Complementares (PUCPR + CPQD) e Configuração do Ambiente (54h)</strong></summary>

* Contexto e direcionamento: investigação do uso de aprendizado federado (*Federated Learning*) para previsão de carga em ambientes *edge computing* voltados às redes 6G, tomando como base o simulador `SimpleSim` (integrado na branch `6G`) e a arquitetura de rede recorrente LSTM proposta por Zeb et al. (2024), adaptada da previsão de tráfego de internet em janelas de 5 minutos para métricas de carga em janelas de 50 ms.
* Revisão Bibliográfica (`12h`) e Curso Certificado pela PUCPR + CPQD (`32h`): levantamento bibliográfico sobre redes 6G, *edge computing*, predição de carga distribuída e aprendizado federado, complementado por curso de 32h com certificado para aprofundamento teórico e técnico.
* Estudo e Configuração do Ambiente de Simulação (`10h`): configuração do ambiente local em Python e compreensão do fluxo inicial do simulador (`Main.py` gerando logs em `request_logs/` e `DatasetBuilder.py` agregando métricas por janela e nó *edge*).

</details>

<details>
<summary><strong>Setembro — Modelagem do Cenário Experimental e Implementação Inicial do Modelo (28h)</strong></summary>

* Modelagem do Cenário Experimental (`18h`): estruturação do pipeline de dados (`DatasetBuilder.py` e `PredictionProblemBuilder.py` com janelas deslizantes) e definição de cenários de carga em nós *edge* (`request_count`, `bandwidth_sum`, `compute_sum` e `compute_mean`), evoluindo de configurações iniciais reduzidas (4 *edges*, 2 *rounds*, 8 janelas por *round*) para testes de expansão de dados (10 *rounds* e 24 janelas por *round*, elevando para 200 amostras/*edge* e reduzindo o `MAE` de `compute_sum` de `15,22` para `8,84` e a *val loss* de `0,1576` para `0,0137`).
* Implementação do Modelo (`10h`): implementação do `CentralizedLSTMForecaster.py` em PyTorch com arquitetura LSTM Encoder-Decoder (100 unidades ocultas, *Huber Loss*, otimizador *Adam*, *scheduler* com $\gamma = 0{,}90$, *split* 65/35 e normalização *MinMax* em `[0, 1]`), além da correção de `_prediction_fieldnames` e da gravação de `centralized_lstm_predictions.csv` em `_write_outputs`.

</details>

<details>
<summary><strong>Outubro — Expansão Multi-Step, Validação e Testes e Execução Experimental (25h)</strong></summary>

* Implementação do Modelo (`8h`): transição para o cenário multi-step e multi-nó (`10` nós *edge*, `80` *rounds*, `60` janelas por *round*, histórico `P=24`, horizonte `Q=12` de `t+1` a `t+12`, inclusão de `compute_max` e `compute_std` no `DatasetBuilder.py`, argumento `--horizon-size 12` e colunas `target_{feature}_t_plus_{1..12}` no `PredictionProblemBuilder.py`, saída de 36 valores — 3 alvos × 12 passos — e métricas por passo no `CentralizedLSTMForecaster.py`, além da evolução do treinamento federado em PyTorch com `loss.backward()`, `optimizer.step()` e agregação via `state_dict()`).
* Validação e Testes (`12h`): verificação da geração de janelas deslizantes, consistência das métricas por horizonte, reprodutibilidade (`seed=1`) e validação dos fluxos centralizado e federado (`FedAvg` e `FedProx`) em ambiente local em CPU.
* Execução dos Experimentos (`5h`): execução das baterias experimentais iniciais para coleta das saídas de previsão, métricas e registros de treinamento.

</details>

<details>
<summary><strong>Novembro — Consolidação das Métricas, Figuras, Relatório e Roteiro (25h)</strong></summary>

* Execução dos Experimentos (`9h`): conclusão das execuções comparativas entre `Centralized (40ep)`, `FedAvg` e `FedProx` ($\mu = 0{,}01$) sob orçamento de 40 épocas nos regimes `40r x 1e` e `10r x 4e` sobre `MultiEdgeTest` (`edge_0` a `edge_9`), registrando `MAE`, `RMSE`, `R²`, perdas, tempos de execução e tráfego acumulado de comunicação (`388,3 MB` em `40r x 1e` vs. `97,1 MB` em `10r x 4e`, redução de 75%).
* Processamento e Análise dos Resultados (`16h`): correção de `IndexError` no `plot_ic_results.py`, geração das figuras (`imagem1.jpeg` a `imagem9.jpeg`) e envio ao Overleaf, análise do *trade-off* comunicação vs. acurácia (`FedAvg 10r x 4e` com `R² = 0,438` vs. `FedProx 10r x 4e` com `R² = 0,075` em `compute_sum`), avaliação da heterogeneidade não-IID por nó e redação do relatório em LaTeX e do roteiro de vídeo.

</details>
