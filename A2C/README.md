# Déploiement du modèle A2C

## Modèle
- Algorithme : A2C
- Configuration : raw
- Seed : 0
- Nombre de features : 60
- Nombre de secteurs : 10
- Timesteps : 500000

## Installation

```bash
pip install -r requirements.txt
```

## Lancement

```bash
streamlit run app.py
```

## Structure

- models/final_model.zip : modèle entraîné
- data/feature_columns.json : ordre des features
- data/sectors.json : secteurs
- config.json : paramètres du modèle
- preprocessing/ : objets de transformation éventuels
