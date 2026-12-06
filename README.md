# Exploitation de Textes : Lexique des Langues Sara et Analyse PNL Avancée

## Vue d'ensemble

Ce projet implémente un pipeline complet d'exploitation de textes et de traitement automatique du langage naturel (PNL), centré sur l'extraction et l'analyse du lexique multilingue des langues Sara. Le travail est divisé en trois composantes principales : extraction de données, exploration statistique et classification de textes avancée.

## Composantes du projet

### Partie A : Extraction du lexique (extraction.py)

Extrait les données lexicales multilingues du document PDF Sara Languages Lexicon. L'extracteur :

- Lit le fichier PDF page par page
- Analyse la disposition en deux colonnes et isole les régions de contenu
- Extrait les termes français et leurs traductions correspondantes dans 14 dialectes Sara
- Traite les caractères spéciaux et les diacritiques en utilisant des mappages Unicode
- Produit les données dans trois formats CSV normalisés

**Dialectes supportés :**
- Bebote (Beb), Bediondo (Bd), Daba (Db), Gor, Gulay (Gu), Kaba_Na (KbN), Kaba (Kbb), Laka (Lk), Mbay (Mb), Mango (Mo), Nar, Ngambay (Ngb), Sar (Sr), Ngam (NgT)

### Partie B : Exploration statistique (exploration.py)

Effectue une analyse statistique complète et la visualisation du lexique Sara :

**Modules d'analyse :**
- **Statistiques de base** : Compte les termes français uniques, les paires de traduction par dialecte et les taux de couverture
- **Analyse de couverture** : Identifie les termes selon les distributions dialectales, calcule la complétude des traductions
- **Statistiques de longueur** : Compare les caractéristiques morphologiques entre dialectes
- **Visualisations** : Génère des graphiques prêts pour la publication (histogrammes, heatmaps, analyses de distribution)

Toutes les visualisations sont automatiquement sauvegardées dans `figures/partie_b/`.

### Partie C : Analyse avancée de textes (analyse.py)

Implémente des techniques d'apprentissage automatique pour la classification de textes et la modélisation thématique en utilisant le dataset DBpedia 14 :

**Composantes :**
1. **TextPreprocessor** : 
   - Chargement de données depuis les datasets HuggingFace
   - Nettoyage et normalisation du texte (minuscules, suppression des URLs, gestion des caractères spéciaux)
   - Suppression des mots vides avec NLTK
   - Vectorisation TF-IDF

2. **TopicModeler** :
   - Implémentation de l'allocation latente de Dirichlet (LDA)
   - Optimisation des hyperparamètres (sélection de k)
   - Évaluation du modèle par perplexité
   - Visualisation et interprétation des thèmes

3. **TextClassifier** :
   - Classification multi-classe avec apprentissage supervisé
   - Plusieurs implémentations de classifieurs (Régression logistique, Naïve Bayes, SVM)
   - Validation croisée et évaluation des performances
   - Analyse de matrice de confusion

4. **TextClusterer** :
   - Clustering non supervisé avec KMeans et Clustering hiérarchique
   - Évaluation par score de silhouette
   - Réduction de dimensionnalité (PCA, t-SNE)
   - Visualisation des clusters

## Structure des répertoires

```
TextMining_TETTEH_ASSIAKOLEY_Clement/
├── README.md                          # Documentation du projet
├── requirements.txt                   # Dépendances Python
├── extraction.py                      # Partie A : Module d'extraction PDF
├── exploration.py                     # Partie B : Module d'analyse statistique
├── analyse.py                         # Partie C : Module PNL avancée
├── SaraLanguagesLexicon.pdf           # Document source pour l'extraction
├── data/
│   ├── sara_wide.csv                  # Lexique en format large (lignes=termes, colonnes=dialectes)
│   ├── sara_long.csv                  # Lexique en format long (une ligne par paire de traduction)
│   └── pairs/
│       ├── bebote_french.csv
│       ├── bediondo_french.csv
│       ├── daba_french.csv
│       ├── gor_french.csv
│       ├── gulay_french.csv
│       ├── kaba_french.csv
│       ├── kaba_na_french.csv
│       ├── laka_french.csv
│       ├── mango_french.csv
│       ├── mbay_french.csv
│       ├── nar_french.csv
│       ├── ngam_french.csv
│       ├── ngambay_french.csv
│       └── sar_french.csv
└── figures/
    └── partie_c/                      # Visualisations générées
        └── [résultats de l'analyse]
```

## Fichiers de données

### Formats CSV

**sara_wide.csv** : Format large avec une ligne par terme français
```
french_term,Beb,Bd,Db,Gor,Gu,KbN,Kbb,Lk,Mb,Mo,Nar,Ngb,Sr,NgT
accompagner,dān,dān,dān,dān,dān,dānā,dān,dān,dān,dān,dān,dān,dān,dān
```

**sara_long.csv** : Format long avec une ligne par paire de traduction
```
french_term,dialect_code,dialect_name,sara_term
accompagner,Beb,Bebote,dān
accompagner,Bd,Bediondo,dān
```

**pairs/** : Fichiers de paires dialecte-français individuels pour une analyse ciblée
- Chaque fichier contient les traductions français-Sara pour un dialecte unique
- Format : `dialect_name_french.csv`

## Dépendances

### Librairies requises

- Python 3.8+
- pandas : Manipulation et analyse de données
- matplotlib : Visualisation en qualité publication
- seaborn : Graphiques statistiques
- scikit-learn : Algorithmes d'apprentissage automatique
- nltk : Boîte à outils pour le traitement du langage naturel
- pymupdf : Traitement et extraction de texte PDF
- regex (re2) : Support d'expressions régulières avancées
- numpy : Calcul numérique
- wordcloud : Visualisation de fréquence de mots
- datasets : Librairie HuggingFace pour les datasets

### Installation

1. Cloner le référentiel :
```bash
git clone https://github.com/asClement/TextMining_TETTEH_ASSIAKOLEY_Clement.git
cd TextMining_TETTEH_ASSIAKOLEY_Clement
```

2. Créer et activer un environnement virtuel Python :
```bash
python -m venv venv
source venv/bin/activate  # Sur Windows : venv\Scripts\activate
```

3. Installer les dépendances :
```bash
pip install -r requirements.txt
```

4. Télécharger les données NLTK requises :
```python
import nltk
nltk.download('stopwords')
```

## Fichiers à télécharger séparément

### Obtenir le PDF lexique

1. **SaraLanguagesLexicon.pdf** : Document source pour l'extraction (Partie A)
   - Contactez l'équipe de recherche ou consultez les ressources institutionnelles
   - Placez le fichier dans la racine du projet : `SaraLanguagesLexicon.pdf`
   - Le fichier est également ignoré par Git pour la confidentialité

### Obtenir les datasets pour la Partie C

Le script `analyse.py` utilise le dataset **DBpedia 14** depuis HuggingFace :

- **Dataset** : `fancyzhx/dbpedia_14`
- **Accès** : Chargé automatiquement par la librairie `datasets` de HuggingFace
- **Taille** : ~570 000 documents d'entraînement + 70 000 de test
- **Langues** : Anglais
- **Téléchargement** : Automatique au premier lancement (environ 1-2 GB)

Les données téléchargées sont stockées localement dans le cache HuggingFace et ne sont pas commises sur GitHub.

**Alternative** : Si vous souhaitez utiliser un dataset local :
```python
# Modifier le chemin dans analyse.py
DATASET_PATH = "chemin/vers/votre/fichier.csv"
TEXT_COLUMN = "colonne_texte"
LABEL_COLUMN = "colonne_label"
```

## Utilisation

### Partie A : Extraire le lexique du PDF

```python
from extraction import SaraExtractor

extractor = SaraExtractor(
    pdf_path="SaraLanguagesLexicon.pdf",
    output_dir="data/"
)
raw_data = extractor.extract()
wide_df = extractor.create_wide_format()
long_df = extractor.create_long_format()
```

Résultats :
- `data/sara_wide.csv`
- `data/sara_long.csv`
- `data/pairs/*.csv` (fichiers individuels par dialecte)

### Partie B : Explorer les statistiques du lexique

```python
from exploration import SaraExplorer

explorer = SaraExplorer(
    wide_csv="data/sara_wide.csv",
    long_csv="data/sara_long.csv",
    figures_dir="figures/"
)

# Générer les analyses
stats = explorer.basic_stats()
coverage_df = explorer.coverage_analysis()
lengths_df = explorer.word_length_stats()

# Générer les visualisations
explorer.plot_pairs_per_dialect()
explorer.plot_coverage_heatmap()
explorer.plot_word_lengths_boxplot()
```

Résultats :
- Console : Résumés statistiques et affichages
- `figures/` : Fichiers PNG avec toutes les visualisations

### Partie C : Analyse avancée de textes

```python
from analyse import TextPreprocessor, TopicModeler, TextClassifier, TextClusterer

# Initialiser le préprocesseur
preprocessor = TextPreprocessor(
    dataset_path="fancyzhx/dbpedia_14",
    text_col="content",
    label_col="label"
)

# Prétraiter les données
texts, labels = preprocessor.preprocess()
X_tfidf, vectorizer = preprocessor.vectorize_tfidf(texts)

# Modélisation thématique
modeler = TopicModeler(preprocessor)
best_k = modeler.select_best_k(k_values=[5, 10, 15, 20])
modeler.display_topics(n_words=10)

# Classification
classifier = TextClassifier(X_tfidf, labels)
classifier.fit_logistic_regression()
classifier.evaluate()
classifier.plot_confusion_matrix()

# Clustering
clusterer = TextClusterer(X_tfidf)
clusterer.kmeans_clustering(n_clusters=10)
clusterer.visualize_clusters()
```

## Résultats attendus

### Résultats Partie A
- Taux de succès de l'extraction et statistiques des données
- Trois fichiers CSV avec données validées et nettoyées

### Résultats Partie B
- Résumés statistiques affichés en console
- Fichiers de visualisation :
  - `pairs_per_dialect.png`
  - `coverage_heatmap.png`
  - `word_lengths_comparison.png`
  - `term_distribution.png`

### Résultats Partie C
- Statistiques du dataset (nombre de documents, distribution des classes)
- Thèmes LDA avec termes représentatifs par thème
- Métriques de classification (précision, rappel, F1)
- Visualisation de matrice de confusion
- Scores d'évaluation des clusters et visualisations

## Spécifications techniques

### Pipeline de traitement de textes

1. **Chargement** : Charger depuis HuggingFace ou fichiers CSV locaux
2. **Nettoyage** : Normaliser le texte (minuscules, suppression des URLs, ponctuation, chiffres)
3. **Filtrage** : Supprimer les mots vides avec NLTK
4. **Vectorisation** : Convertir en matrice TF-IDF (max 5000 features)
5. **Modélisation** : Appliquer les algorithmes ML (LDA, classification, clustering)

### Encodage des caractères

Les langues Sara contiennent des marques diacritiques spéciales. La normalisation Unicode est appliquée :
- Voyelles avec tilde (ḭ, ə̄, etc.)
- Marques tonales (aigüe, grave, macron)
- Caractères spéciaux mappés aux représentations Unicode standard

### Modèles d'apprentissage automatique

**Classification :**
- Régression logistique
- Naïve Bayes multinomial
- SVM linéaire

**Clustering :**
- K-Means (avec optimisation par silhouette)
- Clustering hiérarchique agglomératif

**Modélisation thématique :**
- Allocation latente de Dirichlet (LDA)
- Apprentissage en ligne pour la scalabilité

## Remarques

- Toutes les visualisations sont sauvegardées en haute résolution (300 dpi) pour la publication
- Le projet utilise des divisions train-test stratifiées pour une représentation équilibrée des classes
- La validation croisée (5 plis) est utilisée pour une estimation robuste des performances
- Les modèles utilisent random_state=42 pour la reproductibilité

