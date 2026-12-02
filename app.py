"""Site do Alerta Inteligente: risco de cheia do Rio Cachoeira (Itabuna-BA). Streamlit."""
import pandas as pd
import streamlit as st

import site_cheia as sc

st.set_page_config(page_title="Alerta Inteligente: cheia do Rio Cachoeira", page_icon="🌊")

MESES = ["Janeiro", "Fevereiro", "Março", "Abril", "Maio", "Junho",
         "Julho", "Agosto", "Setembro", "Outubro", "Novembro", "Dezembro"]

# exemplos reais da série da ANA para testar rapidamente
EXEMPLOS = {
    "Preencher manualmente": None,
    "Exemplo: dia tranquilo (15/06/2005)": dict(
        mes=6, chuva_hoje=4.6, chuva_ontem=6.1, chuva_anteontem=1.4, vazao_hoje=38.9, vazao_ontem=55.2,
        vazao_media_7d=73.0, ferradas_hoje=44.4, ferradas_ontem=47.5),
    "Exemplo: chuva forte e rio subindo (18/12/2007)": dict(
        mes=12, chuva_hoje=57.1, chuva_ontem=38.3, chuva_anteontem=15.8, vazao_hoje=865.8, vazao_ontem=99.6,
        vazao_media_7d=140.0, ferradas_hoje=673.0, ferradas_ontem=112.6),
}
PADRAO = dict(mes=1, chuva_hoje=0.0, chuva_ontem=0.0, chuva_anteontem=0.0, vazao_hoje=60.0, vazao_ontem=60.0,
              vazao_media_7d=60.0, ferradas_hoje=50.0, ferradas_ontem=50.0)
for k, v in PADRAO.items():
    st.session_state.setdefault(k, v)


def aplicar_exemplo():
    ex = EXEMPLOS[st.session_state["exemplo"]]
    if ex:
        for k, v in ex.items():
            st.session_state[k] = v


@st.cache_resource
def get_modelo():
    return sc.carregar_modelo()  # carrega o modelo salvo (não treina a cada acesso)


@st.cache_data
def get_tabela():
    return sc.carregar_tabela()


modelo, met = get_modelo()

st.title("🌊 Alerta Inteligente")
st.subheader("Risco de cheia do Rio Cachoeira (Itabuna-BA)")
st.write(f"Informe a chuva e a vazão do rio e veja a **chance de a vazão passar de {met['limiar_m3s']:.0f} m³/s amanhã**, "
         "nível em que as áreas ribeirinhas já são atingidas.")
st.warning("Ferramenta experimental de estudo. Não substitui a Defesa Civil (telefone 199).")

aba1, aba2, aba3 = st.tabs(["Calcular risco", "Consultar um dia do passado", "Como funciona"])

# ------------------------------------------------------------------ aba 1: formulário
with aba1:
    st.selectbox("Começar com um exemplo?", list(EXEMPLOS), key="exemplo", on_change=aplicar_exemplo)
    with st.form("form_risco"):
        st.selectbox("Mês", range(1, 13), format_func=lambda m: MESES[m - 1], key="mes")
        st.markdown("**Chuva média na bacia (mm)**")
        c1, c2, c3 = st.columns(3)
        c1.number_input("Hoje", 0.0, 400.0, step=1.0, key="chuva_hoje")
        c2.number_input("Ontem", 0.0, 400.0, step=1.0, key="chuva_ontem")
        c3.number_input("Anteontem", 0.0, 400.0, step=1.0, key="chuva_anteontem")
        st.markdown("**Vazão do rio em Itabuna, Contorno da BR-101 (m³/s)**")
        d1, d2, d3 = st.columns(3)
        d1.number_input("Hoje ", 0.0, 5000.0, step=10.0, key="vazao_hoje")
        d2.number_input("Ontem ", 0.0, 5000.0, step=10.0, key="vazao_ontem")
        d3.number_input("Média dos últimos 7 dias", 0.0, 5000.0, step=10.0, key="vazao_media_7d")
        st.markdown("**Vazão em Ferradas, a montante (m³/s)**")
        e1, e2 = st.columns(2)
        e1.number_input("Hoje  ", 0.0, 5000.0, step=10.0, key="ferradas_hoje")
        e2.number_input("Ontem  ", 0.0, 5000.0, step=10.0, key="ferradas_ontem")
        enviar = st.form_submit_button("Calcular risco de amanhã")

    if enviar:
        s = st.session_state
        campos = {k: float(s[k]) for k in sc.LIMITES}
        erros = sc.validar(**campos)
        if erros:
            for e in erros:
                st.error(e)
        else:
            try:
                p = sc.prever_formulario(modelo, int(s["mes"]), **campos)
                n = sc.nivel(p)
                st.metric("Chance de cheia amanhã", f"{p * 100:.0f} %")
                if n == "alto":
                    st.error("🔴 **RISCO ALTO.** Fique atento aos avisos da Defesa Civil (199), separe documentos e "
                             "kit de emergência e prepare-se para sair de áreas ribeirinhas.")
                elif n == "medio":
                    st.warning("🟠 **RISCO MÉDIO.** Acompanhe o nível do rio e as informações da Defesa Civil.")
                else:
                    st.success("🟢 **RISCO BAIXO.** Nenhuma cheia esperada para amanhã, mas continue acompanhando.")
                st.caption(f"Faixas: baixo abaixo de {sc.CORTE_MEDIO:.0%}, médio de {sc.CORTE_MEDIO:.0%} a "
                           f"{sc.CORTE_ALTO:.0%}, alto a partir de {sc.CORTE_ALTO:.0%}.")
            except Exception:
                st.error("Não foi possível calcular com esses valores. Confira os campos e tente de novo.")

# ------------------------------------------------------------------ aba 2: dia histórico
with aba2:
    st.write("Escolha uma data entre 1970 e 2019 para ver o que o modelo diria naquele dia e o que de fato aconteceu no dia seguinte.")
    tabela = get_tabela()
    dia = st.date_input("Data", value=pd.Timestamp("2007-12-18"),
                        min_value=pd.Timestamp("1970-08-20"), max_value=pd.Timestamp("2019-01-02"))
    v = sc.construir_variaveis(tabela)
    alvo = pd.Timestamp(dia)
    if alvo not in v.index or v.loc[alvo, sc.VARIAVEIS].isna().any():
        st.info("Não há dados completos da ANA para esse dia. Tente outra data.")
    else:
        linha = v.loc[[alvo]]
        p = float(modelo.predict_proba(linha[sc.VARIAVEIS])[0, 1])
        st.metric("Chance de cheia calculada para o dia seguinte", f"{p * 100:.0f} %")
        st.write(f"Vazão nesse dia: **{linha['vazao_m3s'].iloc[0]:.0f} m³/s** · chuva nos últimos 3 dias: "
                 f"**{linha['chuva72_mm'].iloc[0]:.0f} mm** · risco: **{sc.nivel(p)}**.")
        amanha = tabela[sc.VAZAO_ALVO].asfreq("D").get(alvo + pd.Timedelta(days=1))
        if pd.notna(amanha):
            real = "passou" if amanha >= sc.LIMIAR else "não passou"
            st.write(f"No dia seguinte a vazão foi de **{amanha:.0f} m³/s** e **{real}** do limite de {sc.LIMIAR:.0f} m³/s.")

# ------------------------------------------------------------------ aba 3: como funciona
with aba3:
    st.subheader("Como funciona")
    st.markdown(f"""
**Técnica:** Regressão Logística (scikit-learn), que devolve uma probabilidade entre 0 e 100 %.

**Pergunta que o modelo responde:** a vazão do Rio Cachoeira (estação Contorno da BR-101) passará de
**{met['limiar_m3s']:.0f} m³/s amanhã?** Esse valor é a cheia que volta, em média, a cada 3 anos
(estudo de Farias e Gomes, 2023, UESC).

**Dataset: dados REAIS (não simulados)** da ANA (Agência Nacional de Águas, sistema Hidroweb):
vazão em 2 estações e chuva em 6 postos da bacia, de 1963 a 2026 (os dias com dados completos usados pelo modelo vão de 1970 a 2019).

**Preparação dos dados:** chuva acumulada de 1, 2 e 3 dias, vazão atual, variação da vazão, média móvel de 7 dias,
vazão a montante (Ferradas) e mês do ano (em forma cíclica); escala logarítmica e padronização;
dias com dados faltando são descartados.

**Divisão treino e teste no tempo:** treino de {met['periodo_treino'][0]} a {met['periodo_treino'][1]}
({met['dias_treino']} dias, {met['cheias_treino']} de cheia) e teste de {met['periodo_teste'][0]} a
{met['periodo_teste'][1]} ({met['dias_teste']} dias, {met['cheias_teste']} de cheia), anos que o modelo nunca viu.

**Métricas no teste (corte de 30 %):**
- Das **{met['cheias_teste']}** cheias, o modelo avisou **{met['cheias_avisadas']}** (sensibilidade de {met['recall']:.0%}).
- Precisão de {met['precisao']:.0%}: como cheias são raras, muitos avisos são alarmes falsos
  (cerca de **{met['alarmes_falsos_por_ano']:.0f} por ano**). É a troca escolhida: melhor avisar demais do que deixar de avisar.
- PR-AUC {met['pr_auc']:.2f} e erro de Brier {met['brier']:.3f}.

**Limitações:** poucos eventos de cheia para testar ({met['cheias_teste']}); o modelo não usa previsão de chuva;
a chuva informada deve ser a média da bacia; é uma ferramenta de estudo e não substitui a Defesa Civil.

*O projeto completo (banco MongoDB, bot do Telegram, n8n e geração de alertas com IA) está no repositório
e roda no computador do grupo; este site mostra a parte de previsão do risco.*
""")
