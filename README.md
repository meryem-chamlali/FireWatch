# 🔥 FireWatch

**Plateforme Big Data de détection et de prédiction des risques d’incendie à partir des données satellitaires NASA FIRMS.**

## 1. Présentation

FireWatch exploite les données satellitaires NASA FIRMS pour analyser les détections thermiques et prédire les risques d’incendie au Maroc et en Afrique du Nord.

L’objectif est de construire une chaîne Big Data permettant l’ingestion, le stockage, le traitement et la visualisation des données.

## 2. Architecture

![Architecture du projet FireWatch](docs/Architecture%20projet.png)

Le projet repose sur les technologies suivantes :

- **Kafka** : ingestion et transmission des événements.
- **HDFS** : stockage distribué des données.
- **Apache Spark** : traitement Batch et Streaming.
- **Spark MLlib** : entraînement du modèle de prédiction.
- **PostgreSQL** : stockage des résultats.
- **Streamlit** : visualisation des données et des prédictions.
- **Docker** : déploiement des services.

## 3. Fonctionnement du projet

### 3.1 Ingestion avec Kafka

Le fichier `ingestion/producer.py` lit les données NASA FIRMS depuis des fichiers CSV, prépare les événements au format JSON et les envoie vers Kafka.

Deux topics sont utilisés :

| Topic | Utilisation |
|---|---|
| `firms.detections` | Transmission des événements vers le consommateur chargé de leur archivage dans HDFS. |
| `firms.live` | Transmission des événements vers le module de prédiction en Streaming. |

Le producteur utilise `firms.detections` par défaut. Le topic peut être changé avec l'option `--topic`.

### 3.2 Stockage et traitement

- **HDFS** conserve les données brutes.
- **Spark Batch** réalise les traitements et les analyses historiques.
- **Spark Structured Streaming** traite les événements transmis sur `firms.live`.

### 3.3 Prédiction avec le Machine Learning

Le modèle travaille sur des cellules géographiques de 25 × 25 km et cherche à prédire si au moins une détection d'incendie est susceptible d'apparaître pendant la semaine suivante.

Les algorithmes étudiés sont :
- Régression logistique.
- Random Forest.
- Gradient-Boosted Trees (GBT).

### 3.4 Résultats et visualisation

Les prédictions sont enregistrées dans PostgreSQL et affichées dans un tableau de bord Streamlit.

## 4. Structure du projet

```text
FireWatch/
├── ingestion/
│   ├── producer.py
│   └── consumer.py
├── streaming/
│   └── predict_stream.py
├── batch/
│   └── explore_data.py
├── ml/
│   ├── prepare_ml_data.py
│   ├── feature_engineering.py
│   ├── split_data.py
│   ├── balance_splits.py
│   └── train_model.py
├── dashboard/
│   └── app.py
├── docker-compose.yml
└── README.md
```

## 5. Installation et lancement

Cloner le projet :

```bash
git clone <URL_DU_DEPOT>
cd FireWatch
```

Démarrer les services Docker :

```bash
docker compose up -d
```

Vérifier les conteneurs :

```bash
docker compose ps
```

## 6. Lancer l'ingestion Kafka

Depuis le dossier du projet :

```bash
python ingestion/producer.py --from-year 2025 --interval 0
```

Cette commande envoie les événements vers `firms.detections`.

Pour alimenter le module de prédiction :

```bash
python ingestion/producer.py --from-year 2025 --interval 0 --topic firms.live
```

## 7. Lancer le Streaming

Le module de prédiction consomme les événements du topic `firms.live`.

```bash
docker exec -it firewatch-spark-master bash
```

Puis, dans le conteneur :

```bash
spark-submit /opt/spark-apps/predict_stream.py
```

Le consommateur `consumer.py` est un processus distinct : il lit `firms.detections` et archive les événements dans HDFS.

## 8. Lancer le tableau de bord

Installer les dépendances :

```bash
pip install -r dashboard/requirements.txt
```

Lancer Streamlit :

```bash
streamlit run dashboard/app.py
```

Ouvrir le tableau de bord :

```text
http://localhost:8501
```

## 9. Interfaces des services

| Service | Adresse |
|---|---|
| HDFS NameNode | http://localhost:9870 |
| Spark Master | http://localhost:8080 |
| Streamlit | http://localhost:8501 |

**Remarque :** les fichiers et chemins utilisés dans les commandes doivent correspondre aux volumes définis dans `docker-compose.yml`.

## 10. Arrêter le projet

```bash
docker compose down
```

Pour supprimer également les volumes et les données persistées :

```bash
docker compose down -v
```

**Attention :** cette dernière commande supprime les données stockées dans les volumes Docker.

## 11. Équipe
Projet académique réalisé par une équipe de trois étudiants :
- Chaimae Boulaid
- Hassna Elbahmani
- Meryem Chamlali
## 12. Source des données
NASA FIRMS – Fire Information for Resource Management System

https://firms.modaps.eosdis.nasa.gov/

Données satellitaires utilisées : VIIRS (Visible Infrared Imaging Radiometer Suite).

FireWatch – Une plateforme Big Data combinant Kafka, HDFS, Apache Spark, Machine Learning, PostgreSQL et Streamlit pour la surveillance de l'activité thermique et l'estimation des risques de futures détections satellitaires.
