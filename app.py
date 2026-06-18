import streamlit as st
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

# ==========================================
# 1. Configuração da Interfa    streamlit run app.pyce (Streamlit)
# ==========================================
st.set_page_config(page_title="Preditor de Irrigação", page_icon="🌱")
st.title("🌱 Preditor Inteligente de Irrigação")
st.write("""
Este app usa **TensorFlow** para prever se uma planta precisa de água com base 
na temperatura ambiente e na umidade do solo.
""")

# ==========================================
# 2. Dados Fictícios e Modelo (TensorFlow)
# ==========================================
# X = [Temperatura (ºC), Umidade (%)]
X = np.array([
    [20, 80],  # Frio e úmido -> Não regar (0)
    [25, 70],  # Agradável e úmido -> Não regar (0)
    [22, 60],  # Agradável -> Não regar (0)
    [35, 30],  # Quente e seco -> Regar (1)
    [40, 20],  # Muito quente e seco -> Regar (1)
    [30, 10]   # Seco demais -> Regar (1)
])
y = np.array([0, 0, 0, 1, 1, 1])

# Usamos o st.cache_resource para não treinar o modelo toda vez que você mexer na tela
@st.cache_resource
def carregar_modelo():
    model = keras.Sequential([
        layers.Input(shape=(2,)), # 2 entradas: temp e umidade
        layers.Dense(8, activation='relu'),
        layers.Dense(4, activation='relu'),
        layers.Dense(1, activation='sigmoid') # Saída binária (0 ou 1)
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Treinando silenciosamente (verbose=0)
    model.fit(X, y, epochs=300, verbose=0)
    return model

modelo = carregar_modelo()

# ==========================================
# 3. Interação do Usuário (Streamlit)
# ==========================================
st.sidebar.header("Parâmetros do Solo")
temperatura = st.sidebar.slider("Temperatura (ºC)", min_value=10, max_value=50, value=25)
umidade = st.sidebar.slider("Umidade do Solo (%)", min_value=0, max_value=100, value=50)

# ==========================================
# 4. Previsão e Resultados
# ==========================================
st.markdown("---")
st.subheader("Análise do Modelo")

if st.button("Verificar Necessidade de Água", type="primary"):
    # Prepara o dado no formato que o Keras espera: [[temp, umid]]
    entrada = np.array([[temperatura, umidade]])
    
    # Realiza a previsão
    previsao = modelo.predict(entrada, verbose=0)[0][0]
    
    # Lógica de exibição do resultado
    if previsao >= 0.5:
        st.error(f"🚨 **Atenção!** A planta precisa de água imediatamente. (Risco de seca: {previsao:.1%})")
    else:
        st.success(f"✅ **Tudo certo!** O solo está bom, não precisa regar. (Risco de seca: {previsao:.1%})")

st.markdown("---")
st.caption("Desenvolvido com Streamlit e TensorFlow")