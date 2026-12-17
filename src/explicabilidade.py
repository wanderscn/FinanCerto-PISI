from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


RAIZ_PROJETO = Path(__file__).resolve().parent.parent
PASTA_MODELOS = RAIZ_PROJETO / "modelos"
PASTA_METRICAS = RAIZ_PROJETO / "resultados" / "metricas"
PASTA_GRAFICOS = RAIZ_PROJETO / "resultados" / "graficos"

PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)


def executar_explicabilidade():
    caminho_modelo = PASTA_MODELOS / "random_forest.pkl"
    caminho_dados = PASTA_METRICAS / "X_teste_processado.npz"
    caminho_variaveis = PASTA_METRICAS / "nomes_variaveis.csv"

    modelo = joblib.load(caminho_modelo)

    X_teste = np.load(caminho_dados)["X"]

    nomes_variaveis = pd.read_csv(
        caminho_variaveis
    )["Variavel"].tolist()

    quantidade = min(300, X_teste.shape[0])
    X_amostra = X_teste[:quantidade]

    explicador = shap.TreeExplainer(modelo)
    valores_shap = explicador.shap_values(X_amostra)

    if isinstance(valores_shap, list):
        valores_classe_1 = valores_shap[1]
    elif len(valores_shap.shape) == 3:
        valores_classe_1 = valores_shap[:, :, 1]
    else:
        valores_classe_1 = valores_shap

    importancia = np.abs(valores_classe_1).mean(axis=0)

    df_importancia = pd.DataFrame({
        "Variavel": nomes_variaveis,
        "Importancia_SHAP": importancia
    })

    df_importancia = df_importancia.sort_values(
        by="Importancia_SHAP",
        ascending=False
    )

    df_importancia.to_csv(
        PASTA_METRICAS / "importancia_shap.csv",
        index=False
    )

    plt.figure()
    shap.summary_plot(
        valores_classe_1,
        X_amostra,
        feature_names=nomes_variaveis,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        PASTA_GRAFICOS / "shap_beeswarm.png",
        bbox_inches="tight",
        dpi=300
    )
    plt.close()

    plt.figure()
    shap.summary_plot(
        valores_classe_1,
        X_amostra,
        feature_names=nomes_variaveis,
        plot_type="bar",
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        PASTA_GRAFICOS / "shap_importancia.png",
        bbox_inches="tight",
        dpi=300
    )
    plt.close()

    # EXPLICABILIDADE LOCAL

    probabilidades = modelo.predict_proba(X_amostra)[:, 1]

    indice_local = int(np.argmax(probabilidades))

    valores_individuais = valores_classe_1[indice_local]
    dados_individuais = X_amostra[indice_local]

    valor_base = explicador.expected_value

    if isinstance(valor_base, (list, np.ndarray)):
        valor_base = np.asarray(valor_base).flatten()[1]

    explicacao_local = shap.Explanation(
        values=valores_individuais,
        base_values=float(valor_base),
        data=dados_individuais,
        feature_names=nomes_variaveis
    )

    plt.figure()
    shap.plots.waterfall(
        explicacao_local,
        max_display=15,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        PASTA_GRAFICOS / "shap_local.png",
        bbox_inches="tight",
        dpi=300
    )
    plt.close()

    df_local = pd.DataFrame({
        "Variavel": nomes_variaveis,
        "Valor_Observado": dados_individuais,
        "Contribuicao_SHAP": valores_individuais
    })

    df_local["Impacto"] = np.where(
        df_local["Contribuicao_SHAP"] > 0,
        "Aumenta o risco previsto",
        "Reduz o risco previsto"
    )

    df_local["Contribuicao_Absoluta"] = (
        df_local["Contribuicao_SHAP"].abs()
    )

    df_local = df_local.sort_values(
        by="Contribuicao_Absoluta",
        ascending=False
    )

    df_local.to_csv(
        PASTA_METRICAS / "explicacao_shap_local.csv",
        index=False
    )

    print("Analise SHAP concluida!")

    print("\nVariaveis mais importantes globalmente:")
    print(df_importancia.head(10))

    print("\nExplicabilidade local:")
    print("Indice da observacao:", indice_local)
    print("Probabilidade prevista de inadimplencia:",
          round(probabilidades[indice_local], 4))

    print("\nPrincipais contribuicoes individuais:")
    print(df_local.head(10))


if __name__ == "__main__":
    executar_explicabilidade()