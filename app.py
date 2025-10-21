import streamlit as st
import pandas as pd
import pickle
import os

# Configuration de la page
st.set_page_config(
    page_title="Prédiction Prix Maisons",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS personnalisé
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 10px;
        border: none;
        font-size: 18px;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #FF6B6B;
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(255, 75, 75, 0.3);
    }
    .css-1d391kg {
        padding: 1rem 1rem 1rem;
    }
    h1 {
        color: #FF4B4B;
        font-size: 3rem !important;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .stAlert {
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# Chemins des fichiers
model_path = os.path.join("src", "gbr.pkl")
scaler_path = os.path.join("src", "scaler.pkl")
features_path = os.path.join("src", "feature_columns.pkl")

# Charger le modèle, scaler et colonnes
@st.cache_resource
def load_models():
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(features_path, "rb") as f:
        feature_columns = pickle.load(f)
    return model, scaler, feature_columns

try:
    model, scaler, feature_columns = load_models()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f" Erreur lors du chargement des modèles: {str(e)}")

# En-tête
st.title("Prédiction du Prix des Maisons")
st.markdown("---")

if model_loaded:
    # Métriques en haut
    col_metric1, col_metric2, col_metric3 = st.columns(3)
    with col_metric1:
        st.metric(" Nombre de Features", len(feature_columns))
    with col_metric2:
        st.metric(" Modèle", "Gradient Boosting")
    with col_metric3:
        st.metric(" Statut", "Prêt")

    st.markdown("---")

    # Interface utilisateur - saisie des features
    st.header("📝 Entrez les caractéristiques de la maison")
    st.markdown("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Informations générales")
        MSSubClass = st.number_input(
            "MSSubClass (Type de construction)", 
            min_value=20, max_value=190, value=60, 
            help="Type de construction: 20=1-STORY 1946+, 60=2-STORY 1946+, etc."
        )
        OverallQual = st.slider(
            " Qualité générale", 
            1, 10, 7,
            help="Note la qualité générale du matériau et de la finition (1=Très pauvre, 10=Excellent)"
        )
        YearBuilt = st.number_input(
            "Année de construction", 
            min_value=1872, max_value=2025, value=2000
        )

    with col2:
        st.subheader("Surfaces")
        LotArea = st.number_input(
            "Superficie du terrain (pieds²)", 
            min_value=500, max_value=200000, value=8000,
            help="Superficie du terrain en pieds carrés"
        )
        GrLivArea = st.number_input(
            "Surface habitable (pieds²)", 
            min_value=300, max_value=6000, value=1500,
            help="Surface habitable au-dessus du sol en pieds carrés"
        )
        TotalBsmtSF = st.number_input(
            "Surface sous-sol (pieds²)", 
            min_value=0, max_value=6000, value=1000,
            help="Surface totale du sous-sol en pieds carrés"
        )

    with col3:
        st.subheader("Équipements")
        GarageCars = st.slider(
            "Places de garage", 
            0, 4, 2,
            help="Capacité du garage en nombre de voitures"
        )
        FullBath = st.slider(
            "Salles de bain complètes", 
            0, 4, 2,
            help="Nombre de salles de bain complètes au-dessus du sol"
        )
        HalfBath = st.slider(
            "Demi-salles de bain", 
            0, 2, 0,
            help="Nombre de demi-salles de bain au-dessus du sol"
        )

    st.markdown("---")

    # Bouton de prédiction centré
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        predict_button = st.button("Prédire le prix de la maison", type="primary")

    if predict_button:
        with st.spinner('Calcul de la prédiction en cours...'):
            try:
                # Créer un DataFrame avec les données saisies
                input_data = pd.DataFrame({
                    "MSSubClass": [MSSubClass],
                    "LotArea": [LotArea],
                    "OverallQual": [OverallQual],
                    "YearBuilt": [YearBuilt],
                    "GrLivArea": [GrLivArea],
                    "GarageCars": [GarageCars],
                    "TotalBsmtSF": [TotalBsmtSF],
                    "FullBath": [FullBath]
                })
                
                # Étape 1: One-hot encoding (identique à l'entraînement)
                input_encoded = pd.get_dummies(input_data, drop_first=True)
                
                # Étape 2: Aligner avec les colonnes d'entraînement
                input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)
                
                # Étape 3: Mise à l'échelle
                input_scaled = scaler.transform(input_encoded)
                
                # Étape 4: Prédiction
                prediction = model.predict(input_scaled)
                
                st.markdown("---")
                
                # Affichage du résultat avec style
                st.balloons()
                
                col_result1, col_result2, col_result3 = st.columns([1, 2, 1])
                with col_result2:
                    st.markdown(f"""
                    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                                padding: 2rem; 
                                border-radius: 15px; 
                                text-align: center;
                                box-shadow: 0 10px 30px rgba(0,0,0,0.2);'>
                        <h2 style='color: white; margin: 0; font-size: 1.5rem;'>💰 Prix Estimé</h2>
                        <h1 style='color: white; margin: 10px 0; font-size: 3.5rem; font-weight: bold;'>
                            ${prediction[0]:,.2f}
                        </h1>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("")
                
                # Afficher les détails dans un expander stylé
                with st.expander("Voir les détails de la prédiction"):
                    detail_col1, detail_col2 = st.columns(2)
                    with detail_col1:
                        st.metric("Features utilisées", f"{input_encoded.shape[1]} / {len(feature_columns)}")
                        st.metric("Shape des données", f"{input_encoded.shape}")
                    with detail_col2:
                        st.metric("Valeur brute", f"{prediction[0]:,.2f}")
                        st.metric("Prix par pied² habitable", f"${prediction[0]/GrLivArea:.2f}")
                    
                    st.markdown("**Récapitulatif des entrées:**")
                    st.dataframe(input_data, use_container_width=True)
                    
            except Exception as e:
                st.error(f"❌ Erreur lors de la prédiction: {str(e)}")
                with st.expander("🔍 Détails de l'erreur"):
                    st.exception(e)

# Section d'information dans la sidebar
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/000000/home.png", width=150)
    
    st.header("ℹ️ À propos")
    st.markdown("""
    Cette application utilise le **Machine Learning** pour prédire le prix des maisons 
    en fonction de leurs caractéristiques.
    
    ### Modèle
    - **Algorithme:** Gradient Boosting Regressor
    - **Features:** 511 caractéristiques
    - **Preprocessing:** StandardScaler + One-Hot Encoding
    
    ### Caractéristiques principales
    """)
    
    features_info = {
        "MSSubClass": "Type de construction",
        "LotArea": "Superficie du terrain",
        "OverallQual": "Qualité générale (1-10)",
        "YearBuilt": "Année de construction",
        "GrLivArea": "Surface habitable",
        "GarageCars": "Places de garage",
        "TotalBsmtSF": "Surface du sous-sol",
        "FullBath": "Salles de bain complètes"
    }
    
    for feature, description in features_info.items():
        st.markdown(f"**{feature}:** {description}")
    
    st.markdown("---")
    
    if model_loaded:
        st.success(f"Modèle chargé avec succès!")
        st.info(f"{len(feature_columns)} features disponibles")
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <small>Créé avec ❤️ using Streamlit</small>
    </div>
    """, unsafe_allow_html=True)