import streamlit as st
import pandas as pd
import joblib

# Configuração da página
st.set_page_config(page_title="Teste do Modelo de Homologação", page_icon="🌱", layout="centered")

st.title("🌱 Previsão de Homologação em SC")
st.markdown("Este aplicativo permite testar o modelo treinado para prever se um registro será **Homologado** ou **Não Homologado**.")

# Carregar modelo treinado
modelo = joblib.load("modelo.pkl")  # salve seu modelo com joblib.dump(modelo, "modelo.pkl")
le_dict = joblib.load("label_encoders.pkl")  # se você salvou os encoders

# Inputs do usuário
st.header("Insira os dados para previsão")

especie = st.text_input("Espécie")
categoria = st.text_input("Categoria")
cultivar = st.text_input("Cultivar")
municipio = st.text_input("Município")
ano = st.number_input("Ano", min_value=2000, max_value=2030, step=1)
area_num = st.number_input("Área (ha)", min_value=0.0, step=0.1)
producao_num = st.number_input("Produção (ton)", min_value=0.0, step=0.1)

# Preparar entrada
if st.button("Rodar previsão"):
    # Codificar variáveis categóricas com os encoders salvos
    especie_cod = le_dict['especie'].transform([especie])[0] if especie in le_dict['especie'].classes_ else 0
    categoria_cod = le_dict['categoria'].transform([categoria])[0] if categoria in le_dict['categoria'].classes_ else 0
    cultivar_cod = le_dict['cultivar'].transform([cultivar])[0] if cultivar in le_dict['cultivar'].classes_ else 0
    municipio_cod = le_dict['municipio'].transform([municipio])[0] if municipio in le_dict['municipio'].classes_ else 0

    X_new = pd.DataFrame([{
        'especie_cod': especie_cod,
        'categoria_cod': categoria_cod,
        'cultivar_cod': cultivar_cod,
        'municipio_cod': municipio_cod,
        'ano': ano,
        'area_num': area_num,
        'producao_num': producao_num
    }])

    pred = modelo.predict(X_new)[0]
    prob = modelo.predict_proba(X_new)[0]

    st.subheader("Resultado da previsão")
    if pred == 1:
        st.success(f"✅ Homologado (probabilidade: {prob[1]:.2f})")
    else:
        st.error(f"❌ Não Homologado (probabilidade: {prob[0]:.2f})")

# Explicação de uso
st.markdown("---")
st.markdown("### ℹ️ Como usar")
st.markdown("""
1. Preencha os campos com valores plausíveis do seu caso.
2. Clique em **Rodar previsão** para ver o resultado.
3. O modelo retorna se o registro seria homologado ou não, junto com a probabilidade.
4. Este app é apenas para testes acadêmicos e não substitui análise técnica oficial.
""")