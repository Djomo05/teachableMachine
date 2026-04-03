import streamlit as st
from PIL import Image
import os
from utils.predict import make_prediction, load_prediction_model

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Classificateur de Vehicules",
    page_icon="assets/icon.png" if os.path.exists("assets/icon.png") else None,
    layout="centered",
    initial_sidebar_state="expanded",
)

# --- LOAD CUSTOM STYLES ---
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

styles_path = os.path.join("assets", "styles.css")
if os.path.exists(styles_path):
    local_css(styles_path)

# --- TOP BAR ---
st.markdown("""
    <div class="topbar">
        <span class="topbar-title">Classificateur de Vehicules</span>
    </div>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<div class="sidebar-brand">Classificateur</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section-label">NAVIGATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-nav-item active">Classification</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">A PROPOS</div>', unsafe_allow_html=True)
    st.markdown("""
        <div class="sidebar-about">
            <p>Application de classification de vehicules par apprentissage profond.</p>
            <table class="sidebar-info-table">
                <tr><td class="info-label">Architecture</td><td>TensorFlow / Keras</td></tr>
                <tr><td class="info-label">Entree</td><td>224 x 224</td></tr>
                <tr><td class="info-label">Classes</td><td>Voiture, Velo, Autre</td></tr>
            </table>
        </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">EQUIPE</div>', unsafe_allow_html=True)
    st.markdown("""
        <div class="sidebar-about">
            <p>Aymen Belghith</p>
            <p>Landry Djomo Lowe</p>
            <p>Kouame Koffi</p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-footer">&copy; 2026 Classificateur de Vehicules</div>', unsafe_allow_html=True)

# --- PAGE HEADER ---
st.markdown("""
    <div class="page-header">
        <h1 class="page-title">Classification</h1>
        <p class="page-subtitle">Televersez ou capturez une image de vehicule pour identifier s'il s'agit d'une voiture ou d'un velo.</p>
    </div>
""", unsafe_allow_html=True)

# --- STATS CARDS ---
st.markdown("""
    <div class="stats-row">
        <div class="stat-card">
            <div class="stat-icon">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#6366f1" stroke-width="2"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
            </div>
            <div class="stat-label">Modele</div>
            <div class="stat-value">MobileNet V2</div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#6366f1" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M9 21V9"/></svg>
            </div>
            <div class="stat-label">Taille d'entree</div>
            <div class="stat-value">224 x 224</div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#6366f1" stroke-width="2"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
            </div>
            <div class="stat-label">Classes</div>
            <div class="stat-value">3</div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#6366f1" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
            </div>
            <div class="stat-label">Seuil</div>
            <div class="stat-value">70 %</div>
        </div>
    </div>
""", unsafe_allow_html=True)

# --- DOCUMENTATION EXPANDER (replaces modal) ---
with st.expander("Documentation du projet"):
    st.markdown("""
    #### Objectif

    Ce projet a ete developpe dans le cadre du cours de **Science des donnees** (Hiver 2026).
    L'objectif est de concevoir une application web capable de classifier automatiquement
    des images de vehicules en trois categories : **Voiture**, **Velo/Moto**
    et **Autre**.

    ---

    #### Architecture du modele

    | Parametre | Valeur |
    |---|---|
    | **Base** | MobileNet V2 (transfert d'apprentissage) |
    | **Plateforme** | Google Teachable Machine |
    | **Format** | TensorFlow SavedModel |
    | **Taille d'entree** | 224 x 224 pixels (RGB) |
    | **Classes** | Voiture, Velo/Moto, Autre |
    | **Seuil de confiance** | 70 % |

    ---

    #### Fonctionnement

    1. **Acquisition de l'image** — L'utilisateur televerse une image ou capture une photo
       via la camera integree.

    2. **Pre-traitement** — L'image est redimensionnee a 224x224 pixels, puis normalisee
       avec la formule `(pixel / 127.5) - 1` pour obtenir des valeurs entre -1 et 1.

    3. **Inference** — L'image normalisee est transmise au modele MobileNet V2 qui produit
       un vecteur de probabilites pour chaque classe.

    4. **Decision** — La classe avec la probabilite la plus elevee est selectionnee.
       Si cette probabilite est inferieure au seuil de 70 %, le resultat
       est marque comme *Non reconnu*.

    ---

    #### Donnees d'entrainement

    Les images utilisees pour entrainer le modele proviennent de jeux de donnees
    publics disponibles sur **Kaggle** :

    - [Kaggle Datasets — Cars & Bikes](https://www.kaggle.com/datasets)

    Une troisieme classe (*Autre*) a ete ajoutee avec des images variees
    (logos, objets, paysages) afin que le modele puisse identifier les images
    qui ne correspondent a aucune des deux categories principales.

    ---

    #### Technologies utilisees

    | Composant | Technologie |
    |---|---|
    | **Interface** | Streamlit (Python) |
    | **Modele** | TensorFlow / Keras 3 |
    | **Entrainement** | Google Teachable Machine |
    | **Pre-traitement** | Pillow, NumPy |
    | **Camera** | OpenCV / Streamlit Camera Input |

    ---

    #### Equipe

    - **Aymen Belghith**
    - **Landry Djomo Lowe**
    - **Kouame Koffi**
    """)

# --- INPUT METHOD ---
st.markdown('<div class="section-label">Methode d\'entree</div>', unsafe_allow_html=True)

input_method = st.radio(
    "input_method",
    ("Televerser une image", "Utiliser la camera"),
    horizontal=True,
    label_visibility="collapsed"
)

# --- INPUT LOGIC ---
image = None

if input_method == "Televerser une image":
    uploaded_file = st.file_uploader(
        "Televersez une photo de vehicule",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
else:
    captured_img = st.camera_input("Capturer")
    if captured_img is not None:
        image = Image.open(captured_img).convert("RGB")

# --- PREDICTION & RESULTS (ABOVE THE IMAGE) ---
if image is not None:
    with st.spinner("Analyse en cours..."):
        label, confidence = make_prediction(image)

        if label:
            display_label = label.split(" ", 1)[-1] if " " in label else label
            display_label = display_label.upper()

            is_unknown = display_label == "UNKNOWN"

            if is_unknown:
                status_class = "status-unknown"
                status_text = "NON RECONNU"
                message = "L'image fournie ne semble pas correspondre a une voiture ou un velo."
                message_type = "error"
            elif confidence > 0.8:
                status_class = "status-success"
                status_text = "CONFIANCE ELEVEE"
                message = f"Le modele est confiant que cette image contient un(e) {display_label.lower()}."
                message_type = "success"
            else:
                status_class = "status-warning"
                status_text = "CONFIANCE FAIBLE"
                message = f"Le modele predit qu'il s'agit d'un(e) {display_label.lower()}, mais avec une certitude limitee."
                message_type = "warning"

            st.markdown(f"""
                <div class="result-container">
                    <div class="result-header">
                        <div class="section-label" style="margin:0;">Resultat</div>
                        <span class="status-badge {status_class}">{status_text}</span>
                    </div>
                    <div class="result-body">
                        <div class="result-main">
                            <div class="result-label-text">Prediction</div>
                            <div class="result-label-value">{display_label}</div>
                        </div>
                        <div class="result-main">
                            <div class="result-label-text">Confiance</div>
                            <div class="result-label-value">{confidence:.1%}</div>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            st.progress(float(confidence))

            if message_type == "error":
                st.error(message)
            elif message_type == "success":
                st.success(message)
            else:
                st.warning(message)

    # Image preview BELOW the result
    st.markdown('<div class="section-label">Apercu de l\'image</div>', unsafe_allow_html=True)
    st.image(image, use_container_width=True)

else:
    st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#94a3b8" stroke-width="1.5">
                    <rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>
                    <path d="M21 15l-5-5L5 21"/>
                </svg>
            </div>
            <p class="empty-state-title">Aucune image fournie</p>
            <p class="empty-state-subtitle">Selectionnez une methode d'entree ci-dessus pour commencer la classification.</p>
        </div>
    """, unsafe_allow_html=True)