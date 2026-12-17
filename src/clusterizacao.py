
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans, HDBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples

from src.preprocessamento import (
    carregar_dados,
    preparar_dados,
    preparar_dados_clusterizacao
)


RAIZ_PROJETO = Path(__file__).resolve().parent.parent

PASTA_MODELOS = RAIZ_PROJETO / "modelos"
PASTA_METRICAS = RAIZ_PROJETO / "resultados" / "metricas"
PASTA_PROCESSADOS = RAIZ_PROJETO / "dados" / "processados"
PASTA_GRAFICOS = RAIZ_PROJETO / "resultados" / "graficos"

for pasta in [
    PASTA_MODELOS,
    PASTA_METRICAS,
    PASTA_PROCESSADOS,
    PASTA_GRAFICOS
]:
    pasta.mkdir(parents=True, exist_ok=True)


def executar_clusterizacao():

    print("Carregando dados...")

    df = carregar_dados()
    df_selecionado = preparar_dados(df)

    X, y, scaler, X_padronizado = preparar_dados_clusterizacao(
        df_selecionado
    )

    print("Aplicando PCA...")

    pca = PCA(
        n_components=17,
        random_state=42
    )

    X_pca = pca.fit_transform(X_padronizado)

    variancia = pca.explained_variance_ratio_.sum() * 100

    print("Dimensões após PCA:", X_pca.shape)
    print("Variância preservada:", round(variancia, 2), "%")

    # --------------------------------
    # K-MEANS: TESTES DE K=2 ATÉ K=20
    # --------------------------------

    print("\nTestando K-Means de K=2 até K=20...")

    resultados_kmeans = []
    modelos_kmeans = {}

    for k in range(2, 21):

        print("Testando K =", k)

        modelo = MiniBatchKMeans(
            n_clusters=k,
            random_state=42,
            batch_size=2048,
            n_init=3
        )

        clusters = modelo.fit_predict(X_pca)

        silhouette = silhouette_score(
            X_pca,
            clusters,
            sample_size=10000,
            random_state=42
        )

        resultados_kmeans.append({
            "K": k,
            "INERCIA": modelo.inertia_,
            "SILHOUETTE": silhouette
        })

        modelos_kmeans[k] = modelo

    metricas_kmeans = pd.DataFrame(resultados_kmeans)

    metricas_kmeans.to_csv(
        PASTA_METRICAS / "metricas_clusters.csv",
        index=False
    )

    melhor_k = int(
        metricas_kmeans.loc[
            metricas_kmeans["SILHOUETTE"].idxmax(),
            "K"
        ]
    )

    modelo_kmeans = modelos_kmeans[melhor_k]
    clusters = modelo_kmeans.predict(X_pca)

    print("\nMelhor K encontrado:", melhor_k)

    # --------------------------------
    # GRÁFICO DE INÉRCIA E SILHOUETTE
    # --------------------------------

    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(
        metricas_kmeans["K"],
        metricas_kmeans["INERCIA"],
        marker="o"
    )

    ax1.set_xlabel("Quantidade de clusters (K)")
    ax1.set_ylabel("Inércia")
    ax1.set_title("Inércia por quantidade de clusters")
    ax1.grid(True)

    plt.tight_layout()

    plt.savefig(
        PASTA_GRAFICOS / "inercia_kmeans.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(10, 5))

    plt.plot(
        metricas_kmeans["K"],
        metricas_kmeans["SILHOUETTE"],
        marker="o"
    )

    plt.xlabel("Quantidade de clusters (K)")
    plt.ylabel("Silhouette")
    plt.title("Silhouette por quantidade de clusters")
    plt.xticks(range(2, 21))
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        PASTA_GRAFICOS / "silhouette_kmeans.png",
        dpi=300
    )

    plt.close()

    # --------------------------------
    # GRÁFICOS DE SILHOUETTE POR CLUSTER
    # --------------------------------

    print("\nGerando gráficos de Silhouette por cluster...")

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(X_pca),
        size=min(5000, len(X_pca)),
        replace=False
    )

    X_amostra = X_pca[indices]

    for k in [2, 3, 5]:

        modelo = modelos_kmeans[k]
        labels = modelo.predict(X_amostra)

        valores = silhouette_samples(
            X_amostra,
            labels
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        y_inferior = 10

        for cluster in range(k):

            valores_cluster = valores[labels == cluster]
            valores_cluster.sort()

            tamanho = len(valores_cluster)
            y_superior = y_inferior + tamanho

            ax.fill_betweenx(
                np.arange(y_inferior, y_superior),
                0,
                valores_cluster
            )

            ax.text(
                -0.05,
                y_inferior + tamanho / 2,
                str(cluster)
            )

            y_inferior = y_superior + 10

        ax.set_title(
            f"Gráfico de Silhouette por cluster - K={k}"
        )

        ax.set_xlabel("Coeficiente de Silhouette")
        ax.set_ylabel("Clusters")

        ax.axvline(
            metricas_kmeans.loc[
                metricas_kmeans["K"] == k,
                "SILHOUETTE"
            ].iloc[0],
            linestyle="--"
        )

        ax.set_yticks([])
        ax.set_xlim(-0.2, 1)

        plt.tight_layout()

        plt.savefig(
            PASTA_GRAFICOS / f"silhouette_clusters_k{k}.png",
            dpi=300
        )

        plt.close()

    # --------------------------------
    # HDBSCAN
    # --------------------------------

    print("\nExecutando HDBSCAN em uma amostra...")

    indices_hdbscan = rng.choice(
        len(X_pca),
        size=min(15000, len(X_pca)),
        replace=False
    )

    X_hdbscan = X_pca[indices_hdbscan]

    modelo_hdbscan = HDBSCAN(
        min_cluster_size=100,
        min_samples=20,
        n_jobs=-1
    )

    clusters_hdbscan = modelo_hdbscan.fit_predict(X_hdbscan)

    df_hdbscan = pd.DataFrame({
        "INDICE_REGISTRO": indices_hdbscan,
        "CLUSTER": clusters_hdbscan
    })

    df_hdbscan.to_csv(
        PASTA_PROCESSADOS / "dados_hdbscan_amostra.csv",
        index=False
    )

    quantidade_clusters = len(
        set(clusters_hdbscan) - {-1}
    )

    percentual_ruido = (
        np.sum(clusters_hdbscan == -1)
        / len(clusters_hdbscan)
        * 100
    )

    mascara = clusters_hdbscan != -1

    if (
        quantidade_clusters >= 2
        and mascara.sum() > quantidade_clusters
    ):

        silhouette_hdbscan = silhouette_score(
            X_hdbscan[mascara],
            clusters_hdbscan[mascara],
            sample_size=min(5000, mascara.sum()),
            random_state=42
        )

    else:
        silhouette_hdbscan = np.nan

    metricas_hdbscan = pd.DataFrame([{
        "AMOSTRA": len(X_hdbscan),
        "QUANTIDADE_CLUSTERS": quantidade_clusters,
        "REGISTROS_RUIDO": int(np.sum(clusters_hdbscan == -1)),
        "PERCENTUAL_RUIDO": percentual_ruido,
        "SILHOUETTE": silhouette_hdbscan
    }])

    metricas_hdbscan.to_csv(
        PASTA_METRICAS / "metricas_hdbscan.csv",
        index=False
    )

    distribuicao_hdbscan = (
        pd.Series(clusters_hdbscan)
        .value_counts()
        .sort_index()
        .rename_axis("CLUSTER")
        .reset_index(name="QUANTIDADE")
    )

    distribuicao_hdbscan.to_csv(
        PASTA_METRICAS / "distribuicao_hdbscan.csv",
        index=False
    )


    # --------------------------------
    # PERFIL DOS CLUSTERS HDBSCAN
    # --------------------------------

    df_amostra_hdbscan = df_selecionado.iloc[
        indices_hdbscan
    ].copy()

    df_amostra_hdbscan["CLUSTER"] = clusters_hdbscan

    perfil_hdbscan = df_amostra_hdbscan.groupby("CLUSTER").agg({
        "IDADE": "mean",
        "AMT_INCOME_TOTAL": "mean",
        "AMT_CREDIT": "mean",
        "AMT_ANNUITY": "mean",
        "AMT_GOODS_PRICE": "mean",
        "CNT_CHILDREN": "mean",
        "CNT_FAM_MEMBERS": "mean",
        "TARGET": ["sum", "mean", "count"]
    })

    perfil_hdbscan.to_csv(
        PASTA_METRICAS / "perfil_hdbscan.csv"
    )


    # --------------------------------
    # PERFIL DOS CLUSTERS K-MEANS
    # --------------------------------

    df_resultado = df_selecionado.copy()
    df_resultado["CLUSTER"] = clusters

    perfil_numerico = df_resultado.groupby("CLUSTER").agg({
        "IDADE": "mean",
        "AMT_INCOME_TOTAL": "mean",
        "AMT_CREDIT": "mean",
        "AMT_ANNUITY": "mean",
        "AMT_GOODS_PRICE": "mean",
        "CNT_CHILDREN": "mean",
        "CNT_FAM_MEMBERS": "mean",
        "TARGET": ["sum", "mean", "count"]
    })

    perfil_numerico.to_csv(
        PASTA_METRICAS / "perfil_clusters.csv"
    )

    distribuicao = (
        df_resultado["CLUSTER"]
        .value_counts()
        .sort_index()
        .rename_axis("CLUSTER")
        .reset_index(name="QUANTIDADE")
    )

    distribuicao["PERCENTUAL"] = (
        distribuicao["QUANTIDADE"]
        / len(df_resultado)
        * 100
    )

    distribuicao.to_csv(
        PASTA_METRICAS / "distribuicao_clusters.csv",
        index=False
    )

    df_resultado.to_csv(
        PASTA_PROCESSADOS / "dados_clusterizados.csv",
        index=False
    )

    # --------------------------------
    # SALVAR MODELOS
    # --------------------------------

    joblib.dump(
        scaler,
        PASTA_MODELOS / "scaler_clusterizacao.pkl"
    )

    joblib.dump(
        pca,
        PASTA_MODELOS / "pca.pkl"
    )

    joblib.dump(
        modelo_kmeans,
        PASTA_MODELOS / "kmeans.pkl"
    )

    # --------------------------------
    # RESULTADOS
    # --------------------------------

    print("\nCLUSTERIZAÇÃO CONCLUÍDA!")

    print("\nResultados K-Means:")
    print(metricas_kmeans.to_string(index=False))

    print("\nMelhor K:", melhor_k)

    print("\nResultados HDBSCAN:")
    print(metricas_hdbscan.to_string(index=False))

    print("\nDistribuição HDBSCAN:")
    print(distribuicao_hdbscan)

    print("\nPerfil dos clusters K-Means:")
    print(perfil_numerico)

    print("\nArquivos salvos em:")
    print(PASTA_METRICAS)
    print(PASTA_GRAFICOS)


if __name__ == "__main__":
    executar_clusterizacao()