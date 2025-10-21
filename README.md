# 🏠 Projet IA/ML — Prédiction des Prix des Maisons

Ce projet consiste à développer un modèle de **machine learning** capable de prédire le prix des maisons à partir de différentes caractéristiques.  
Le jeu de données utilisé provient de la compétition Kaggle **"House Prices - Advanced Regression Techniques"**.  
L’objectif est de construire un modèle performant capable d’estimer avec précision les prix des maisons en fonction des variables fournies.

---

## 🧩 Compétition Kaggle
- **Dataset** : [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)  
- **Score du modèle** : **87.16% (R² score)**  

---

## 📁 Structure du projet
- `house_price_prediction.ipynb` : Notebook Jupyter contenant le code complet — analyse exploratoire (EDA), prétraitement, ingénierie des caractéristiques, entraînement et prédiction.  
- `submission.csv` : Fichier CSV contenant les prédictions finales des prix des maisons sur le jeu de test.  
- `gbr.pkl` : Modèle entraîné **GradientBoostingRegressor** sauvegardé au format pickle pour réutilisation ou déploiement.  
- `app.py` : Application web **Streamlit** pour la prédiction des prix des maisons.  

---

## 🧰 Bibliothèques utilisées
- **NumPy**
- **Pandas**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **XGBoost**
- **Streamlit**

---

## 🔍 Chargement et Analyse des Données
- Les jeux de données d’entraînement et de test sont chargés depuis des fichiers CSV.  
- Une **analyse exploratoire (EDA)** est réalisée pour comprendre la structure et les caractéristiques du jeu de données.  
- Des visualisations (histogrammes, boxplots, heatmaps, etc.) sont utilisées pour observer la distribution des variables et détecter les valeurs manquantes.  

---

## ⚙️ Prétraitement des Données
- Les valeurs manquantes sont traitées par **imputation** ou **suppression**, selon le cas.  
- Les variables catégorielles sont encodées avec la méthode **One-Hot Encoding**.  
- Les variables numériques sont **normalisées/standardisées** afin d’améliorer la performance du modèle.  

---

## 🤖 Sélection et Entraînement du Modèle
Plusieurs algorithmes de régression ont été testés :  
- **Linear Regression**  
- **SVR**  
- **SGDRegressor**  
- **KNeighborsRegressor**  
- **DecisionTreeRegressor**  
- **RandomForestRegressor**  
- **GradientBoostingRegressor**  
- **XGBRegressor**  
- **MLPRegressor**

Chaque modèle a été évalué à l’aide d’une **validation croisée (cross-validation)** basée sur le **score R²**.  
Le **GradientBoostingRegressor** a été retenu pour ses performances supérieures.

---

## 📈 Évaluation et Prédiction
- Le modèle final est entraîné sur l’ensemble du jeu de données d’entraînement.  
- Les prédictions sur le jeu de test sont générées et sauvegardées dans `submission.csv`.  
- Le modèle entraîné est enregistré dans le fichier `gbr.pkl` pour une utilisation ultérieure (par exemple, dans une application Streamlit).  

---

## 🌐 Application Streamlit (`app.py`)

Une application web intuitive a été développée avec **Streamlit** pour permettre à l’utilisateur de prédire le prix d’une maison en saisissant ses caractéristiques.  
L’application :
- Charge le modèle et le scaler sauvegardés  
- Prend les entrées de l’utilisateur (surface, année, qualité, etc.)  
- Transforme les données (scaling + one-hot encoding)  
- Affiche la prédiction du prix sous forme stylisée  

---

### ▶️ Exécution de l’application

```bash
streamlit run app.py

## 🗒️ Remarques supplémentaires
- Le fichier `submission.csv` contient les prédictions prêtes à être soumises sur Kaggle.  
- Le modèle `gbr.pkl` peut être rechargé facilement sans avoir à réentraîner le modèle.  

---

## 💬 Contact
👨‍💻 **Auteur** : Faycal Zegumouni  
🔗 [LinkedIn](https://www.linkedin.com/in/faycal-zegumouni-345b281a6/)  
📧 Email : fzegumouni@gmail.com  

---
