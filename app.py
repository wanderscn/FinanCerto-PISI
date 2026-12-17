from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dash import Dash, dcc, html, Input, Output


# =====================================================
# CAMINHOS E DADOS
# =====================================================

RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ / "dados" / "processados"
METRICAS = RAIZ / "resultados" / "metricas"
GRAFICOS = RAIZ / "resultados" / "graficos"

df = pd.read_csv(DADOS / "dados_selecionados.csv")

metricas_modelos = pd.read_csv(METRICAS / "metricas_classificacao.csv")
comparacao = pd.read_csv(METRICAS / "comparacao_treino_teste.csv")
validacao = pd.read_csv(METRICAS / "validacao_cruzada.csv")

perfil_clusters = pd.read_csv(METRICAS / "perfil_clusters.csv")
perfil_hdbscan = pd.read_csv(METRICAS / "perfil_hdbscan.csv")
metricas_clusters = pd.read_csv(METRICAS / "metricas_clusters.csv")
metricas_hdbscan = pd.read_csv(METRICAS / "metricas_hdbscan.csv")

justica_genero = pd.read_csv(METRICAS / "justica_genero.csv")
justica_idade = pd.read_csv(METRICAS / "justica_idade.csv")

importancia_shap = pd.read_csv(METRICAS / "importancia_shap.csv")
explicacao_local = pd.read_csv(METRICAS / "explicacao_shap_local.csv")


# =====================================================
# CONFIGURACOES
# =====================================================

CORES = {
    "fundo": "#F5F7FB",
    "card": "#FFFFFF",
    "texto": "#172033",
    "secundario": "#64748B",
    "azul": "#2563EB",
    "verde": "#16A34A",
    "vermelho": "#DC2626",
    "roxo": "#7C3AED"
}

TEMA_GRAFICO = "plotly_white"

idade_min = int(df["IDADE"].min())
idade_max = int(df["IDADE"].max())

tipos_renda = sorted(
    df["NAME_INCOME_TYPE"].dropna().unique().tolist()
)


# =====================================================
# FUNCOES AUXILIARES
# =====================================================

def formatar_numero(valor):
    return f"{valor:,.0f}".replace(",", ".")


def formatar_percentual(valor):
    return f"{valor * 100:.2f}%".replace(".", ",")


def criar_card(titulo, valor, descricao, cor):
    return html.Div(
        [
            html.P(titulo, className="card-titulo"),
            html.H2(valor, style={"color": cor}),
            html.P(descricao, className="card-descricao")
        ],
        className="card"
    )


def configurar_grafico(fig, altura=350):
    fig.update_layout(
        template=TEMA_GRAFICO,
        height=altura,
        margin=dict(l=25, r=25, t=45, b=30),
        font=dict(
            family="Arial",
            color=CORES["texto"]
        ),
        paper_bgcolor="white",
        plot_bgcolor="white"
    )
    return fig


def titulo_secao(texto, descricao=None):
    elementos = [
        html.H3(texto, className="secao-titulo")
    ]

    if descricao:
        elementos.append(
            html.P(descricao, className="secao-descricao")
        )

    return html.Div(elementos)


def criar_tabela(dados, colunas):
    return html.Div(
        [
            html.Table(
                [
                    html.Thead(
                        html.Tr([
                            html.Th(coluna["nome"])
                            for coluna in colunas
                        ])
                    ),
                    html.Tbody([
                        html.Tr([
                            html.Td(
                                linha[coluna["campo"]]
                            )
                            for coluna in colunas
                        ])
                        for _, linha in dados.iterrows()
                    ])
                ],
                className="tabela"
            )
        ],
        className="tabela-container"
    )


# =====================================================
# GRAFICOS DA VISAO GERAL
# =====================================================

def grafico_distribuicao(df_filtrado):
    contagem = (
        df_filtrado["TARGET"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .rename_axis("Situacao")
        .reset_index(name="Quantidade")
    )

    contagem["Situacao"] = contagem["Situacao"].map({
        0: "Sem dificuldade registrada",
        1: "Com dificuldade registrada"
    })

    fig = px.pie(
        contagem,
        names="Situacao",
        values="Quantidade",
        hole=0.65,
        title="Distribuicao dos registros por TARGET",
        color="Situacao",
        color_discrete_map={
            "Sem dificuldade registrada": CORES["azul"],
            "Com dificuldade registrada": CORES["vermelho"]
        }
    )

    return configurar_grafico(fig)


def grafico_idade(df_filtrado):
    fig = px.histogram(
        df_filtrado,
        x="IDADE",
        color="TARGET",
        nbins=35,
        barmode="overlay",
        opacity=0.75,
        title="Distribuicao de idade",
        labels={
            "IDADE": "Idade (anos)",
            "TARGET": "Dificuldade registrada"
        },
        color_discrete_map={
            0: CORES["azul"],
            1: CORES["vermelho"]
        }
    )

    return configurar_grafico(fig)


def grafico_renda(df_filtrado):
    resumo = (
        df_filtrado.groupby("TARGET")["AMT_INCOME_TOTAL"]
        .mean()
        .reset_index()
    )

    resumo["Situacao"] = resumo["TARGET"].map({
        0: "Sem dificuldade registrada",
        1: "Com dificuldade registrada"
    })

    fig = px.bar(
        resumo,
        x="Situacao",
        y="AMT_INCOME_TOTAL",
        color="Situacao",
        title="Renda media por situacao",
        labels={
            "Situacao": "",
            "AMT_INCOME_TOTAL": "Renda media"
        },
        color_discrete_map={
            "Sem dificuldade registrada": CORES["azul"],
            "Com dificuldade registrada": CORES["vermelho"]
        }
    )

    return configurar_grafico(fig)


# =====================================================
# APLICACAO DASH
# =====================================================

app = Dash(__name__)
app.title = "FinanCerto"


app.layout = html.Div(
    [
        # MENU LATERAL
        html.Div(
            [
                html.Div(
                    [
                        html.H2("FinanCerto"),
                        html.P("Inteligencia financeira")
                    ],
                    className="logo"
                ),

                html.P("NAVEGACAO", className="menu-label"),

                dcc.Tabs(
                    id="abas",
                    value="visao",
                    vertical=True,
                    children=[
                        dcc.Tab(label="Visao geral", value="visao"),
                        dcc.Tab(label="Analise exploratoria", value="eda"),
                        dcc.Tab(label="Modelos ML", value="modelos"),
                        dcc.Tab(label="Segmentacao", value="clusters"),
                        dcc.Tab(label="Justica algoritmica", value="justica"),
                        dcc.Tab(label="Explicabilidade SHAP", value="shap")
                    ],
                    className="menu-abas"
                ),

                html.Div(
                    [
                        html.P("Projeto academico"),
                        html.Small("Machine Learning e analise financeira")
                    ],
                    className="menu-rodape"
                )
            ],
            className="sidebar"
        ),

        # CONTEUDO PRINCIPAL
        html.Div(
            [
                html.Div(
                    [
                        html.Div([
                            html.H1("Painel de analise"),
                            html.P(
                                "Identificacao de padroes financeiros "
                                "e analise de risco de inadimplencia."
                            )
                        ]),
                        html.Div(
                            "FINANCERTO",
                            className="topo-identidade"
                        )
                    ],
                    className="topbar"
                ),

                html.Div(id="conteudo")
            ],
            className="conteudo-principal"
        )
    ],
    className="aplicacao"
)


# =====================================================
# NAVEGACAO ENTRE PAGINAS
# =====================================================

@app.callback(
    Output("conteudo", "children"),
    Input("abas", "value")
)
def trocar_pagina(aba):

    if aba == "visao":
        return pagina_visao()

    if aba == "eda":
        return pagina_eda()

    if aba == "modelos":
        return pagina_modelos()

    if aba == "clusters":
        return pagina_clusters()

    if aba == "justica":
        return pagina_justica()

    if aba == "shap":
        return pagina_shap()

    return html.P("Pagina nao encontrada.")


# =====================================================
# PAGINA 1 - VISAO GERAL
# =====================================================

def pagina_visao():

    total = len(df)
    casos = int(df["TARGET"].sum())
    percentual = casos / total
    renda_media = df["AMT_INCOME_TOTAL"].mean()

    return html.Div(
        [
            titulo_secao(
                "Visao geral",
                "Resumo dos dados utilizados no projeto."
            ),

            html.Div(
                [
                    criar_card(
                        "Registros analisados",
                        formatar_numero(total),
                        "Solicitacoes presentes na base",
                        CORES["azul"]
                    ),
                    criar_card(
                        "Casos com dificuldade",
                        formatar_numero(casos),
                        "Registros com TARGET igual a 1",
                        CORES["vermelho"]
                    ),
                    criar_card(
                        "Proporcao de casos",
                        formatar_percentual(percentual),
                        "Participacao na base analisada",
                        CORES["roxo"]
                    ),
                    criar_card(
                        "Renda media",
                        "R$ " + formatar_numero(renda_media),
                        "Renda declarada media",
                        CORES["verde"]
                    )
                ],
                className="cards"
            ),

            html.Div(
                [
                    html.Div(
                        dcc.Graph(figure=grafico_distribuicao(df)),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(figure=grafico_idade(df)),
                        className="grafico-card"
                    )
                ],
                className="grade-graficos"
            ),

            html.Div(
                [
                    html.H3("Sobre os dados"),
                    html.P(
                        "A base Home Credit Default Risk foi utilizada "
                        "para estudar padroes financeiros e construir "
                        "modelos de classificacao de risco."
                    ),
                    html.P(
                        "Os resultados representam os registros da base "
                        "analisada e nao devem ser interpretados como "
                        "estimativas da populacao brasileira."
                    )
                ],
                className="informativo"
            )
        ]
    )


# =====================================================
# PAGINA 2 - ANALISE EXPLORATORIA
# =====================================================

def pagina_eda():

    return html.Div(
        [
            titulo_secao(
                "Analise exploratoria",
                "Explore os dados utilizando os filtros."
            ),

            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Faixa etaria"),
                            dcc.RangeSlider(
                                id="filtro-idade",
                                min=idade_min,
                                max=idade_max,
                                step=1,
                                value=[idade_min, idade_max],
                                marks=None,
                                tooltip={
                                    "placement": "bottom",
                                    "always_visible": True
                                }
                            )
                        ],
                        className="filtro"
                    ),

                    html.Div(
                        [
                            html.Label("Tipo de renda"),
                            dcc.Dropdown(
                                id="filtro-renda",
                                options=[
                                    {"label": "Todos", "value": "TODOS"}
                                ] + [
                                    {"label": tipo, "value": tipo}
                                    for tipo in tipos_renda
                                ],
                                value="TODOS",
                                clearable=False
                            )
                        ],
                        className="filtro"
                    )
                ],
                className="filtros"
            ),

            html.Div(id="resumo-filtros", className="cards"),

            html.Div(
                [
                    html.Div(
                        dcc.Graph(id="grafico-eda-idade"),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(id="grafico-eda-renda"),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(id="grafico-eda-distribuicao"),
                        className="grafico-card"
                    )
                ],
                className="grade-graficos"
            )
        ]
    )


@app.callback(
    Output("resumo-filtros", "children"),
    Output("grafico-eda-idade", "figure"),
    Output("grafico-eda-renda", "figure"),
    Output("grafico-eda-distribuicao", "figure"),
    Input("filtro-idade", "value"),
    Input("filtro-renda", "value")
)
def atualizar_eda(faixa, tipo_renda):

    filtrado = df[
        df["IDADE"].between(faixa[0], faixa[1])
    ]

    if tipo_renda != "TODOS":
        filtrado = filtrado[
            filtrado["NAME_INCOME_TYPE"] == tipo_renda
        ]

    total = len(filtrado)
    casos = int(filtrado["TARGET"].sum()) if total else 0
    proporcao = casos / total if total else 0

    cards = [
        criar_card(
            "Registros filtrados",
            formatar_numero(total),
            "Quantidade apos filtros",
            CORES["azul"]
        ),
        criar_card(
            "Casos com dificuldade",
            formatar_numero(casos),
            "TARGET igual a 1",
            CORES["vermelho"]
        ),
        criar_card(
            "Proporcao de casos",
            formatar_percentual(proporcao),
            "Dentro dos registros filtrados",
            CORES["roxo"]
        )
    ]

    if total == 0:
        vazio = go.Figure()
        vazio.update_layout(title="Nenhum registro encontrado")
        return cards, vazio, vazio, vazio

    return (
        cards,
        grafico_idade(filtrado),
        grafico_renda(filtrado),
        grafico_distribuicao(filtrado)
    )


# =====================================================
# PAGINA 3 - MODELOS
# =====================================================

def pagina_modelos():

    tabela_metricas = criar_tabela(
        metricas_modelos.round(4),
        [
            {"campo": "Modelo", "nome": "Modelo"},
            {"campo": "Accuracy", "nome": "Accuracy"},
            {"campo": "Precision", "nome": "Precision"},
            {"campo": "Recall", "nome": "Recall"},
            {"campo": "F1-Score", "nome": "F1-Score"},
            {"campo": "ROC-AUC", "nome": "ROC-AUC"}
        ]
    )

    fig_metricas = px.bar(
        metricas_modelos.melt(
            id_vars="Modelo",
            value_vars=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score",
                "ROC-AUC"
            ],
            var_name="Metrica",
            value_name="Resultado"
        ),
        x="Metrica",
        y="Resultado",
        color="Modelo",
        barmode="group",
        title="Comparacao das metricas no teste"
    )

    fig_cv = px.bar(
        validacao.melt(
            id_vars="Modelo",
            value_vars=[
                "Accuracy_Media",
                "Precision_Media",
                "Recall_Media",
                "F1_Media",
                "ROC_AUC_Media"
            ],
            var_name="Metrica",
            value_name="Media"
        ),
        x="Metrica",
        y="Media",
        color="Modelo",
        barmode="group",
        title="Resultados medios da validacao cruzada"
    )

    fig_treino = go.Figure()

    for _, linha in comparacao.iterrows():
        fig_treino.add_trace(
            go.Bar(
                name=linha["Modelo"],
                x=["Treino", "Teste"],
                y=[
                    linha["Accuracy_Treino"],
                    linha["Accuracy_Teste"]
                ]
            )
        )

    fig_treino.update_layout(
        title="Accuracy: treino versus teste",
        barmode="group"
    )

    return html.Div(
        [
            titulo_secao(
                "Modelos de Machine Learning",
                "Comparacao entre Regressao Logistica e Random Forest."
            ),

            tabela_metricas,

            html.Div(
                [
                    html.Div(
                        dcc.Graph(figure=fig_metricas),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(figure=fig_cv),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(figure=fig_treino),
                        className="grafico-card"
                    )
                ],
                className="grade-graficos"
            ),

            html.Div(
                [
                    html.H3("Analise de overfitting"),
                    html.P(
                        "A Regressao Logistica apresentou diferenca "
                        "pequena entre treino e teste. O Random Forest "
                        "apresentou diferencas maiores, principalmente "
                        "no F1-Score e no ROC-AUC, indicando possivel "
                        "ajuste excessivo aos dados de treinamento."
                    )
                ],
                className="informativo"
            )
        ]
    )


# =====================================================
# PAGINA 4 - CLUSTERIZACAO
# =====================================================

def pagina_clusters():

    fig_kmeans = px.line(
        metricas_clusters,
        x="K",
        y="SILHOUETTE",
        markers=True,
        title="Silhouette por quantidade de clusters - K-Means",
        labels={
            "K": "Quantidade de clusters",
            "SILHOUETTE": "Silhouette"
        }
    )

    fig_inercia = px.line(
        metricas_clusters,
        x="K",
        y="INERCIA",
        markers=True,
        title="Metodo do cotovelo - K-Means"
    )

    melhores = perfil_clusters.sort_values(
        "TARGET_mean",
        ascending=False
    ).head(10).copy()

    melhores["TARGET_mean"] *= 100

    fig_perfil = px.bar(
        melhores,
        x="CLUSTER",
        y="TARGET_mean",
        title="Proporcao de TARGET = 1 por cluster",
        labels={
            "CLUSTER": "Cluster",
            "TARGET_mean": "Casos com dificuldade (%)"
        }
    )

    distribuicao = perfil_clusters[
        ["CLUSTER", "TARGET_count"]
    ].copy()

    fig_tamanho = px.bar(
        distribuicao,
        x="CLUSTER",
        y="TARGET_count",
        title="Quantidade de registros por cluster"
    )

    linha_hdbscan = metricas_hdbscan.iloc[0]

    resumo_hdbscan = html.Div(
        [
            criar_card(
                "Clusters encontrados",
                str(int(linha_hdbscan["QUANTIDADE_CLUSTERS"])),
                "HDBSCAN na amostra",
                CORES["azul"]
            ),
            criar_card(
                "Registros de ruido",
                formatar_numero(linha_hdbscan["REGISTROS_RUIDO"]),
                "Pontos nao associados a clusters",
                CORES["vermelho"]
            ),
            criar_card(
                "Percentual de ruido",
                f'{linha_hdbscan["PERCENTUAL_RUIDO"]:.2f}%'.replace(".", ","),
                "Na amostra de 15.000 registros",
                CORES["roxo"]
            ),
            criar_card(
                "Silhouette",
                f'{linha_hdbscan["SILHOUETTE"]:.4f}',
                "Calculada sem os pontos de ruido",
                CORES["verde"]
            )
        ],
        className="cards"
    )

    return html.Div(
        [
            titulo_secao(
                "Segmentacao de clientes",
                "Resultados da clusterizacao com K-Means e HDBSCAN."
            ),

            html.Div(
                [
                    html.Div(
                        dcc.Graph(figure=fig_kmeans),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(figure=fig_inercia),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(figure=fig_perfil),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(figure=fig_tamanho),
                        className="grafico-card"
                    )
                ],
                className="grade-graficos"
            ),

            titulo_secao("Resultados do HDBSCAN"),
            resumo_hdbscan,

            html.Div(
                [
                    html.P(
                        "O HDBSCAN foi executado em uma amostra de "
                        "15.000 registros. A Silhouette foi calculada "
                        "somente para os pontos classificados em clusters, "
                        "sem incluir os registros de ruido."
                    ),
                    html.P(
                        "Por isso, esse resultado nao deve ser comparado "
                        "diretamente com a Silhouette do K-Means."
                    )
                ],
                className="informativo"
            )
        ]
    )


# =====================================================
# PAGINA 5 - JUSTICA ALGORITMICA
# =====================================================

def pagina_justica():

    fig_genero = px.bar(
        justica_genero.melt(
            id_vars="CODE_GENDER",
            value_vars=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score"
            ],
            var_name="Metrica",
            value_name="Resultado"
        ),
        x="CODE_GENDER",
        y="Resultado",
        color="Metrica",
        barmode="group",
        title="Metricas por genero",
        labels={"CODE_GENDER": "Genero"}
    )

    fig_idade = px.bar(
        justica_idade.melt(
            id_vars="IDADE",
            value_vars=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score"
            ],
            var_name="Metrica",
            value_name="Resultado"
        ),
        x="IDADE",
        y="Resultado",
        color="Metrica",
        barmode="group",
        title="Metricas por faixa etaria",
        labels={"IDADE": "Faixa etaria"}
    )

    fig_taxa = px.bar(
        justica_genero,
        x="CODE_GENDER",
        y="Taxa de falsos positivos",
        title="Taxa de falsos positivos por genero",
        labels={"CODE_GENDER": "Genero"}
    )

    return html.Div(
        [
            titulo_secao(
                "Justica algoritmica",
                "Analise das diferencas de desempenho entre grupos."
            ),

            html.Div(
                [
                    html.Div(
                        dcc.Graph(figure=fig_genero),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(figure=fig_idade),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(figure=fig_taxa),
                        className="grafico-card"
                    )
                ],
                className="grade-graficos"
            ),

            html.Div(
                [
                    html.H3("Interpretacao"),
                    html.P(
                        "As metricas apresentam variacoes entre grupos "
                        "de genero e idade. Essas diferencas indicam "
                        "disparidades no desempenho do classificador, "
                        "mas nao comprovam, isoladamente, discriminacao."
                    ),
                    html.P(
                        "Os resultados devem ser interpretados considerando "
                        "o tamanho dos grupos, a distribuicao dos dados e "
                        "as limitacoes da base utilizada."
                    )
                ],
                className="informativo"
            )
        ]
    )


# =====================================================
# PAGINA 6 - SHAP
# =====================================================

def pagina_shap():

    principais = importancia_shap.head(10).sort_values(
        "Importancia_SHAP",
        ascending=True
    )

    fig_importancia = px.bar(
        principais,
        x="Importancia_SHAP",
        y="Variavel",
        orientation="h",
        title="As 10 variaveis mais importantes"
    )

    local = explicacao_local.head(10).sort_values(
        "Contribuicao_SHAP"
    )

    fig_local = px.bar(
        local,
        x="Contribuicao_SHAP",
        y="Variavel",
        orientation="h",
        color="Impacto",
        title="Contribuicoes SHAP da observacao analisada",
        color_discrete_map={
            "Aumenta o risco previsto": CORES["vermelho"],
            "Reduz o risco previsto": CORES["azul"]
        }
    )

    imagens = [
        ("SHAP Beeswarm", "shap_beeswarm.png"),
        ("Importancia SHAP", "shap_importancia.png"),
        ("Explicabilidade local", "shap_local.png")
    ]

    componentes_imagens = []

    for titulo, arquivo in imagens:
        caminho = GRAFICOS / arquivo

        if caminho.exists():
            componentes_imagens.append(
                html.Div(
                    [
                        html.H4(titulo),
                        html.Img(
                            src=f"/assets/{arquivo}",
                            style={"width": "100%"}
                        )
                    ],
                    className="grafico-card"
                )
            )

    return html.Div(
        [
            titulo_secao(
                "Explicabilidade SHAP",
                "Entenda quais variaveis influenciam as previsoes."
            ),

            html.Div(
                [
                    html.Div(
                        dcc.Graph(figure=fig_importancia),
                        className="grafico-card"
                    ),
                    html.Div(
                        dcc.Graph(figure=fig_local),
                        className="grafico-card"
                    )
                ],
                className="grade-graficos"
            ),

            html.Div(
                componentes_imagens,
                className="grade-graficos"
            ),

            html.Div(
                [
                    html.P(
                        "Valores SHAP positivos aumentam a saida do "
                        "modelo para a classe de inadimplencia, enquanto "
                        "valores negativos reduzem essa saida."
                    ),
                    html.P(
                        "A importancia global representa a media dos "
                        "valores absolutos das contribuicoes SHAP."
                    )
                ],
                className="informativo"
            )
        ]
    )


# =====================================================
# EXECUCAO
# =====================================================

if __name__ == "__main__":
    app.run(debug=True)