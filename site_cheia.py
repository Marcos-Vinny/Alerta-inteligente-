"""Camada do SITE do Alerta Inteligente: prepara dados, treina/carrega o modelo e calcula o risco.

Não usa MongoDB, Telegram, n8n nem Gemini: só o CSV público da ANA (dados/processados/serie_diaria.csv),
para poder rodar na hospedagem gratuita (Streamlit Community Cloud).
As variáveis e o alvo são os mesmos de src/modelo/dados.py.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.modelo import limiares

RAIZ = Path(__file__).resolve().parent
CSV = RAIZ / "dados" / "processados" / "serie_diaria.csv"
ARQ_MODELO = RAIZ / "modelos" / "modelo_site.joblib"
ARQ_METRICAS = RAIZ / "modelos" / "metricas_site.json"

VAZAO_ALVO = "vazao_53180000"       # Contorno da BR-101 (Itabuna)
VAZAO_MONTANTE = "vazao_53170000"   # Ferradas
ANO_CORTE = 2000                    # treina antes de 2000, testa de 2000 em diante
CORTE_MEDIO, CORTE_ALTO = 0.30, 0.60
LIMIAR = limiares.vazao_para_tr(3)  # ~930 m³/s

VARIAVEIS = ["chuva24", "chuva48", "chuva72", "vazao", "delta_vazao", "media_movel_7d",
             "vazao_ferradas", "delta_ferradas", "mes_sen", "mes_cos"]

# limites aceitos nos campos do site (validação)
LIMITES = {
    "chuva_hoje": (0.0, 400.0), "chuva_ontem": (0.0, 400.0), "chuva_anteontem": (0.0, 400.0),
    "vazao_hoje": (0.0, 5000.0), "vazao_ontem": (0.0, 5000.0), "vazao_media_7d": (0.0, 5000.0),
    "ferradas_hoje": (0.0, 5000.0), "ferradas_ontem": (0.0, 5000.0),
}


def _log(x):
    return np.log1p(np.clip(x, 0, None))


def _log_sinal(x):
    return np.sign(x) * np.log1p(np.abs(x))


def construir_variaveis(tabela):
    """Mesma lógica de src/modelo/dados.py: variáveis do dia t a partir da tabela diária."""
    t = tabela.sort_index().asfreq("D")
    chuvas = t[[c for c in t.columns if c.startswith("chuva_")]]
    postos = chuvas.notna().sum(axis=1)
    chuva = chuvas.mean(axis=1).where(postos >= 2)
    q, qf = t[VAZAO_ALVO], t[VAZAO_MONTANTE]
    v = pd.DataFrame(index=t.index)
    v["chuva24"] = _log(chuva)
    v["chuva48"] = _log(chuva.rolling(2, min_periods=2).sum())
    v["chuva72"] = _log(chuva.rolling(3, min_periods=3).sum())
    v["vazao"] = _log(q)
    v["delta_vazao"] = _log_sinal(q.diff())
    v["media_movel_7d"] = _log(q.rolling(7, min_periods=5).mean())
    v["vazao_ferradas"] = _log(qf)
    v["delta_ferradas"] = _log_sinal(qf.diff())
    v["mes_sen"] = np.sin(2 * np.pi * t.index.month / 12)
    v["mes_cos"] = np.cos(2 * np.pi * t.index.month / 12)
    v["vazao_m3s"] = q
    v["chuva72_mm"] = chuva.rolling(3, min_periods=3).sum()
    return v


def carregar_tabela():
    return pd.read_csv(CSV, index_col="data", parse_dates=True)


def conjunto(tabela):
    v = construir_variaveis(tabela)
    amanha = tabela.sort_index().asfreq("D")[VAZAO_ALVO].shift(-1)
    y = (amanha >= LIMIAR).astype(float)
    y[amanha.isna()] = np.nan
    return v.assign(y=y, vazao_amanha=amanha).dropna(subset=VARIAVEIS + ["y"])


def treinar_e_salvar(salvar=True):
    d = conjunto(carregar_tabela())
    corte = pd.Timestamp(f"{ANO_CORTE}-01-01")
    tr, te = d[d.index < corte], d[d.index >= corte]
    modelo = Pipeline([("escala", StandardScaler()),
                       ("modelo", LogisticRegression(class_weight="balanced", max_iter=5000))])
    modelo.fit(tr[VARIAVEIS], tr["y"])
    p = modelo.predict_proba(te[VARIAVEIS])[:, 1]
    y = te["y"].astype(int).to_numpy()
    prev = (p >= CORTE_MEDIO).astype(int)
    anos = max((te.index.max() - te.index.min()).days / 365.25, 1)
    m = {
        "limiar_m3s": round(float(LIMIAR), 1),
        "periodo_treino": [str(tr.index.min().date()), str(tr.index.max().date())],
        "periodo_teste": [str(te.index.min().date()), str(te.index.max().date())],
        "dias_treino": int(len(tr)), "dias_teste": int(len(te)),
        "cheias_treino": int(tr["y"].sum()), "cheias_teste": int(y.sum()),
        "recall": round(float(recall_score(y, prev, zero_division=0)), 3),
        "precisao": round(float(precision_score(y, prev, zero_division=0)), 3),
        "pr_auc": round(float(average_precision_score(y, p)), 3),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "alarmes_falsos_por_ano": round(float(((prev == 1) & (y == 0)).sum() / anos), 1),
        "cheias_avisadas": int(((prev == 1) & (y == 1)).sum()),
    }
    if salvar:
        ARQ_MODELO.parent.mkdir(exist_ok=True)
        joblib.dump(modelo, ARQ_MODELO)
        ARQ_METRICAS.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return modelo, m


def carregar_modelo():
    """Carrega o modelo salvo; se faltar ou for incompatível com a versão do scikit-learn, retreina."""
    try:
        return joblib.load(ARQ_MODELO), json.loads(ARQ_METRICAS.read_text(encoding="utf-8"))
    except Exception:
        try:
            return treinar_e_salvar(True)
        except Exception:
            return treinar_e_salvar(False)


def nivel(p):
    return "alto" if p >= CORTE_ALTO else "medio" if p >= CORTE_MEDIO else "baixo"


def prever_formulario(modelo, mes, chuva_hoje, chuva_ontem, chuva_anteontem, vazao_hoje, vazao_ontem,
                      vazao_media_7d, ferradas_hoje, ferradas_ontem):
    """Converte o que o usuário digitou nas 10 variáveis do modelo e devolve a probabilidade."""
    linha = pd.DataFrame([{
        "chuva24": _log(chuva_hoje),
        "chuva48": _log(chuva_hoje + chuva_ontem),
        "chuva72": _log(chuva_hoje + chuva_ontem + chuva_anteontem),
        "vazao": _log(vazao_hoje),
        "delta_vazao": _log_sinal(vazao_hoje - vazao_ontem),
        "media_movel_7d": _log(vazao_media_7d),
        "vazao_ferradas": _log(ferradas_hoje),
        "delta_ferradas": _log_sinal(ferradas_hoje - ferradas_ontem),
        "mes_sen": np.sin(2 * np.pi * mes / 12),
        "mes_cos": np.cos(2 * np.pi * mes / 12),
    }])[VARIAVEIS]
    return float(modelo.predict_proba(linha)[0, 1])


def validar(**campos):
    """Devolve a lista de problemas encontrados nos campos (vazia se estiver tudo certo)."""
    erros = []
    for nome, (lo, hi) in LIMITES.items():
        v = campos.get(nome)
        if v is None or not np.isfinite(v):
            erros.append(f"Preencha o campo '{nome}'.")
        elif not lo <= v <= hi:
            erros.append(f"'{nome}' deve estar entre {lo:g} e {hi:g}.")
    return erros
