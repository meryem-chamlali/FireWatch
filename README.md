# 🔥 FireWatch

**Plateforme Big Data d'analyse et de prédiction des risques liés à l'activité thermique à partir des données satellitaires NASA FIRMS.**

FireWatch est un projet académique qui vise à exploiter les données satellitaires de la NASA afin d'analyser l'activité thermique, d'étudier son évolution dans le temps et dans l'espace, et d'estimer la probabilité de futures détections thermiques.

Le projet combine les technologies Big Data, le traitement distribué, le Machine Learning et la Business Intelligence au sein d'une architecture intégrée.

---

# 1. Objectifs du projet

L'objectif principal de FireWatch est de concevoir et de développer une plateforme Big Data capable de transformer des données satellitaires volumineuses en informations exploitables pour la surveillance de l'activité thermique et l'aide à la décision.

Les objectifs spécifiques sont :

- **Collecter les données satellitaires** : exploiter les données de détection thermique provenant de NASA FIRMS.
- **Assurer l'ingestion des données** : mettre en place une chaîne de transmission des événements à l'aide d'Apache Kafka.
- **Stocker les données à grande échelle** : utiliser HDFS pour assurer un stockage distribué des données.
- **Nettoyer et préparer les données** : détecter les anomalies, traiter les données invalides et préparer les données pour les analyses.
- **Réaliser des analyses descriptives** : étudier les tendances temporelles, les répartitions géographiques et les caractéristiques thermiques des détections.
- **Calculer des indicateurs pertinents** : mesurer l'évolution de l'activité thermique selon différentes dimensions.
- **Développer un modèle prédictif** : exploiter les historiques de détections pour estimer la probabilité d'une nouvelle détection thermique durant la semaine suivante.
- **Assurer le traitement en continu** : intégrer les nouveaux événements à travers Spark Structured Streaming.
- **Faciliter l'interprétation des résultats** : présenter les analyses et les prédictions dans un tableau de bord interactif.

# 2. Présentation générale du projet

FireWatch repose sur l'exploitation des données NASA FIRMS (*Fire Information for Resource Management System*), qui fournit des observations satellitaires de points chauds et d'anomalies thermiques.

Les données utilisées proviennent notamment du capteur VIIRS (*Visible Infrared Imaging Radiometer Suite*).

Une détection thermique correspond à une anomalie détectée par satellite. Elle constitue un indicateur utile pour la surveillance, mais ne représente pas systématiquement un incendie confirmé.

La plateforme met en œuvre deux approches complémentaires :

- **Analyse historique (Batch)** : traitement des données stockées afin d'étudier les tendances, les statistiques et les caractéristiques de l'activité thermique.
- **Analyse en continu (Streaming)** : réception et traitement des nouveaux événements afin de produire des prédictions à partir du modèle Machine Learning.

Les résultats sont ensuite centralisés dans PostgreSQL et exploités dans une interface interactive développée avec Streamlit.

# 3. Architecture du projet

![Architecture du projet FireWatch](docs/Architecture%20projet.png)

L'architecture de FireWatch s'organise autour de plusieurs couches complémentaires :

| Couche | Technologie | Rôle |
|---|---|---|
| Ingestion | Apache Kafka | Transmission des événements satellitaires |
| Stockage | HDFS | Conservation distribuée des données |
| Traitement Batch | Apache Spark | Nettoyage, exploration et calcul des indicateurs |
| Traitement Streaming | Spark Structured Streaming | Traitement des événements en continu |
| Machine Learning | Spark MLlib | Entraînement et prédiction |
| Base de données | PostgreSQL | Stockage des résultats et des prédictions |
| Visualisation | Streamlit | Exploration et visualisation des résultats |
| Infrastructure | Docker | Conteneurisation et orchestration des services |

# 4. Fonctionnement détaillé

## 4.1. Ingestion des données avec Apache Kafka

La première étape consiste à lire les données satellitaires depuis des fichiers CSV NASA FIRMS.

Le script `ingestion/producer.py` :

1. Lit les fichiers de données.
2. Prépare les enregistrements.
3. Transforme les événements en objets JSON.
4. Transmet les événements vers les topics Kafka.

Deux topics sont utilisés dans l'organisation actuelle du projet :

| Topic | Utilisation |
|---|---|
| `firms.detections` | Transmission des événements au consommateur chargé de leur archivage dans HDFS |
| `firms.live` | Transmission des événements au module de prédiction en Streaming |

Le producteur utilise `firms.detections` par défaut. Le topic peut être modifié à l'aide de l'option `--topic`.

## 4.2. Stockage distribué avec HDFS

HDFS (*Hadoop Distributed File System*) assure le stockage distribué des données.

Il permet de conserver les données à différentes étapes du traitement :

- **Raw** : données brutes issues de l'ingestion.
- **Processed/Clean** : données nettoyées et préparées.
- **Indicators** : résultats des analyses et indicateurs calculés.
- **Splits** : jeux de données préparés pour l'entraînement et l'évaluation du modèle.

Cette organisation permet de séparer les données originales des résultats produits par les traitements.

## 4.3. Traitement Batch avec Apache Spark

Le traitement Batch constitue la partie analytique historique de FireWatch.

Il repose sur Apache Spark afin de traiter les données stockées dans HDFS de manière distribuée.

Les principales opérations sont :

**a. Exploration descriptive**

Le script `batch/explore_data.py` réalise :

- Le comptage global des détections.
- L'exploration de la structure des données.
- Le calcul des statistiques descriptives.
- L'identification des valeurs manquantes.
- L'analyse des doublons.
- La vérification des coordonnées et des valeurs FRP.
- Le contrôle des années et des pays.

**b. Nettoyage des données**

Le script `batch/clean_data.py` assure notamment :

- La vérification des identifiants.
- Le traitement des doublons.
- Le contrôle des coordonnées géographiques.
- La vérification des dates et des valeurs thermiques.
- L'identification des valeurs FRP extrêmes.

**c. Calcul des indicateurs**

Le script `batch/indicators.py` permet de produire plusieurs indicateurs :

- Nombre de détections par pays et par année.
- Évolution mensuelle, trimestrielle et hebdomadaire.
- Répartition saisonnière.
- Statistiques de la puissance radiative FRP.
- Répartition des niveaux de confiance.
- Comparaison des détections de jour et de nuit.
- Analyse des types de détection.
- Corrélations entre les variables thermiques.
- Analyse des zones géographiques les plus actives.
- Calcul des taux de détections de confiance élevée.

Les résultats sont enregistrés dans HDFS au format Parquet avec compression Snappy.

**d. Préparation des données pour le Machine Learning**

Les données historiques sont transformées afin de construire des observations spatio-temporelles adaptées à l'apprentissage automatique.

Cette étape comprend notamment l'agrégation des détections par cellule géographique et par semaine, ainsi que la création de variables explicatives à partir de l'activité historique.

## 4.4. Machine Learning : estimation des futures détections

La partie Machine Learning constitue l'un des principaux composants de FireWatch.

L'objectif est d'estimer si une cellule géographique enregistrera au moins une détection thermique répondant au critère de confiance retenu pendant la semaine suivante.

**a. Définition de la granularité**

L'espace géographique est découpé en cellules de **25 km × 25 km**.

Les observations sont ensuite organisées selon une granularité hebdomadaire.

**b. Variables explicatives**

Le modèle exploite plusieurs catégories de variables :

- Activité historique des détections.
- Nombre de détections de confiance élevée.
- Puissance radiative FRP.
- Nombre de semaines d'activité.
- Historique des détections sur plusieurs semaines.
- Variables temporelles et saisonnières.

**c. Algorithmes étudiés**

Trois algorithmes de classification sont étudiés :

- Régression logistique (*Logistic Regression*).
- Forêt aléatoire (*Random Forest*).
- Arbres de décision boostés par gradient (*Gradient-Boosted Trees*).

**d. Entraînement et évaluation**

Le processus comprend :

1. La séparation des données en ensembles d'entraînement, de validation et de test.
2. L'entraînement des différents algorithmes.
3. La comparaison de leurs performances.
4. L'optimisation des hyperparamètres (*Hyperparameter Tuning*).
5. La détermination d'un seuil de classification.
6. L'évaluation du modèle final.

Les principales métriques étudiées sont :

- Precision.
- Recall.
- F1-score.
- PR-AUC.
- Matrice de confusion.

Les variables les plus importantes sont également étudiées afin de mieux comprendre les facteurs utilisés par le modèle dans ses prédictions.

**e. Interprétation du résultat**

Le modèle produit un score associé à chaque observation. Ce score est comparé à un seuil de classification afin de produire une prédiction binaire.

- Classe 1 : détection thermique attendue selon la définition de la cible.
- Classe 0 : aucune détection correspondant à la cible n'est prédite.

Il s'agit d'une estimation de futures détections satellitaires et non d'une confirmation d'incendie.

## 4.5. Traitement en continu avec Spark Structured Streaming

La partie Streaming permet de traiter les événements reçus depuis Kafka.

Le script `streaming/predict_stream.py` :

1. Se connecte au topic Kafka `firms.live`.
2. Récupère les nouveaux événements.
3. Prépare les variables nécessaires à la prédiction.
4. Charge le modèle Machine Learning sauvegardé.
5. Récupère le seuil de classification associé au modèle.
6. Calcule le score de prédiction.
7. Compare le score au seuil.
8. Enregistre les résultats dans PostgreSQL.

Le traitement utilise Spark Structured Streaming avec un mécanisme de checkpoint afin de gérer la progression du traitement.

Le consommateur `streaming/consumer.py` est un processus distinct. Il lit les événements du topic `firms.detections` et assure leur archivage dans HDFS.

## 4.6. Stockage des résultats avec PostgreSQL

PostgreSQL constitue la couche de persistance des résultats produits par les traitements.

Il permet notamment de conserver les informations associées aux prédictions :

- Identifiant de la cellule géographique.
- Pays et coordonnées.
- Période concernée.
- Nombre de détections.
- Score calculé par le modèle.
- Classe prédite.
- Seuil de classification.
- Version du modèle.
- Date de génération du résultat.

Cette base de données sert de source aux visualisations du tableau de bord.

## 4.7. Visualisation avec Streamlit

L'interface utilisateur est développée avec Streamlit.

Elle permet de consulter les résultats et d'explorer les informations produites par FireWatch à travers plusieurs espaces d'analyse :

- **Synthèse de la semaine** : aperçu des principales informations et statistiques.
- **Carte des risques** : représentation géographique des zones selon les résultats de prédiction.
- **Classement des régions** : comparaison des régions selon leur activité thermique.
- **Liste des zones** : consultation des cellules et des informations associées.
- **Historique des détections** : exploration des événements historiques.
- **Analyse des tendances et associations** : étude des relations statistiques entre l'activité historique et les détections futures.
- **Rapports périodiques** : consultation et génération de rapports de synthèse.

L'objectif du tableau de bord est de rendre les résultats accessibles et compréhensibles pour faciliter l'analyse et l'aide à la décision.

# 5. Résultats et visualisations du projet

Les résultats des différents traitements sont organisés dans le répertoire `docs/`.

## 5.1. Analyse descriptive

Les visualisations descriptives permettent d'explorer la répartition et les caractéristiques des détections.

![Synthèse de l'analyse descriptive](docs/Analyse%20descriptive/synthese_analyse_descriptive.png)

## 5.2. Indicateurs statistiques

Les graphiques permettent d'étudier les évolutions temporelles, les différences géographiques et les caractéristiques thermiques.

![Synthèse des indicateurs](docs/Indicateurs/synthese_indicateurs.png)

## 5.3. Évaluation des modèles Machine Learning

Les résultats de comparaison, de tuning et d'évaluation permettent d'analyser les performances des modèles étudiés.

![Comparaison des modèles](docs/Machine_Learning/01_comparaison_modeles_balanced_v1.png)

![Tuning et évaluation du modèle final](docs/Machine_Learning/02_tuning_et_modele_final_balanced_v1.png)

# 6. Technologies et outils utilisés

| Technologie | Utilisation |
|---|---|
| Python | Développement des scripts |
| Apache Kafka | Ingestion et transmission des événements |
| Apache Hadoop / HDFS | Stockage distribué |
| Apache Spark | Traitement distribué des données |
| Spark Structured Streaming | Traitement en continu |
| Spark MLlib | Modélisation prédictive |
| PostgreSQL | Persistance des résultats |
| Streamlit | Tableau de bord interactif |
| Pandas / Matplotlib | Préparation et visualisation des résultats |
| Docker / Docker Compose | Conteneurisation et gestion des services |
| NASA FIRMS / VIIRS | Source des données satellitaires |

# 7. Organisation du projet

```text
FireWatch/
│
├── ingestion/
│   ├── producer.py
│   └── requirements.txt
│
├── batch/
│   ├── explore_data.py
│   ├── clean_data.py
│   ├── indicators.py
│   ├── prepare_ml_data.py
│   ├── feature_engineering.py
│   ├── split_data.py
│   ├── balance_splits.py
│   └── train_model.py
│
├── streaming/
│   ├── consumer.py
│   └── predict_stream.py
│
├── database/
│   └── init.sql
│
├── dashboard/
│   ├── app.py
│   └── requirements.txt
│
├── docs/
│   ├── Analyse descriptive/
│   ├── Indicateurs/
│   ├── Machine_Learning/
│   └── Architecture projet.png
│
├── infra/
│   └── docker-compose.yml
│
├── data/
│
├── models/
│
├── README.md
└── .gitignore
```

*Remarque : cette arborescence présente les principaux composants du projet. Les chemins exacts doivent correspondre à la structure effective du dépôt.*

# 8. Installation et lancement

## 8.1. Prérequis

Avant de lancer le projet, il est nécessaire de disposer de :

- Python 3.
- Docker Desktop et Docker Compose.
- Git.
- Les fichiers de données NASA FIRMS utilisés par le projet.

## 8.2. Cloner le dépôt

```bash
git clone <URL_DU_DEPOT>
cd FireWatch
```

## 8.3. Démarrer l'infrastructure

```bash
docker compose up -d
```

Vérifier l'état des conteneurs :

```bash
docker compose ps
```

## 8.4. Lancer l'ingestion Kafka

Depuis la racine du projet :

```bash
python ingestion/producer.py --from-year 2025 --interval 0
```

Cette commande utilise le topic `firms.detections` par défaut.

Pour alimenter le module de prédiction en Streaming :

```bash
python ingestion/producer.py --from-year 2025 --interval 0 --topic firms.live
```

## 8.5. Lancer le traitement Streaming

Accéder au conteneur Spark Master :

```bash
docker exec -it firewatch-spark-master bash
```

Puis lancer le traitement :

```bash
spark-submit /opt/spark-apps/predict_stream.py
```

Le consommateur chargé de l'archivage HDFS doit être lancé séparément.

## 8.6. Lancer le tableau de bord

Installer les dépendances :

```bash
pip install -r dashboard/requirements.txt
```

Démarrer Streamlit :

```bash
streamlit run dashboard/app.py
```

Accéder à l'interface :

```text
http://localhost:8501
```

# 9. Interfaces des services

| Service | Adresse locale |
|---|---|
| HDFS NameNode | http://localhost:9870 |
| Spark Master | http://localhost:8080 |
| Streamlit | http://localhost:8501 |

Les adresses dépendent des ports configurés dans le fichier `docker-compose.yml`.

# 10. Arrêt de l'infrastructure

Pour arrêter les services :

```bash
docker compose down
```

Pour arrêter les services et supprimer également les volumes Docker :

```bash
docker compose down -v
```

**Attention :** la deuxième commande peut supprimer les données persistées dans les volumes Docker. Elle doit être utilisée uniquement si leur suppression est souhaitée.

# 11. Limites et perspectives

FireWatch constitue une plateforme expérimentale d'analyse et d'estimation de futures détections thermiques. Plusieurs améliorations peuvent être envisagées :

- Intégrer davantage de sources satellitaires afin d'enrichir les observations.
- Étendre la couverture géographique et temporelle des données.
- Améliorer la gestion des déséquilibres entre les classes.
- Renforcer l'évaluation du modèle sur des périodes indépendantes.
- Optimiser les performances du traitement Streaming.
- Enrichir les visualisations géographiques et temporelles.
- Ajouter des mécanismes de suivi de la qualité et de la dérive des données.
- Étudier l'intégration de données météorologiques pour enrichir les variables explicatives.

Les prédictions doivent être interprétées comme des estimations statistiques de futures détections satellitaires et non comme des alertes confirmant la survenue d'un incendie.

# 12. Équipe du projet

Projet académique réalisé par une équipe de trois étudiants :

- Chaimae Boulaid
- Hassna Elbahmani
- Meryem Chamlali

# 13. Source des données

**NASA FIRMS – Fire Information for Resource Management System**

Site officiel : https://firms.modaps.eosdis.nasa.gov/

Les données exploitées proviennent notamment du capteur VIIRS (*Visible Infrared Imaging Radiometer Suite*).

---

**FireWatch — De la donnée satellitaire à l'aide à la décision : une approche Big Data combinant ingestion, stockage distribué, analyse historique, Machine Learning et traitement en continu.**
