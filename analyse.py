"""
Partie C — Analyse avancée sur votre dataset personnel.

Complétez les trois classes :
  - TextPreprocessor  : prétraitement et vectorisation
  - TopicModeler      : modélisation thématique (LDA)
  - TextClassifier    : classification supervisée
  - TextClusterer     : clustering non supervisé

Remplacez DATASET_PATH par le chemin vers votre fichier de données,
et TEXT_COLUMN / LABEL_COLUMN par les noms des colonnes appropriées.

Consultez le sujet pour connaître votre dataset assigné.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import LatentDirichletAllocation, PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             silhouette_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import regex as re
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from functools import lru_cache
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------
# CONFIGURATION — à adapter selon votre dataset
# ---------------------------------------------------------------

DATASET_PATH  = "https://huggingface.co/datasets/fancyzhx/dbpedia_14"   # chemin vers votre fichier
TEXT_COLUMN   = "content"                 # colonne contenant le texte
LABEL_COLUMN  = "label"                # colonne contenant la catégorie
FIGURES_DIR   = Path("figures/partie_c")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================
# 1. PRÉTRAITEMENT
# ==============================================================

class TextPreprocessor:
    """
    Charge, nettoie et vectorise le dataset personnel.
    """

    def __init__(self, dataset_path: str, text_col: str, label_col: str):
        """
        Args:
            dataset_path : Chemin vers le fichier de données (CSV ou chargé via HuggingFace)
            text_col     : Nom de la colonne texte
            label_col    : Nom de la colonne étiquette
        """
        self.text_col  = text_col
        self.label_col = label_col
        self.df        = None  # DataFrame brut
        self.texts     = None  # Série de textes nettoyés
        self.labels    = None  # Série d'étiquettes

    def load(self):
        """
        Charge les données depuis un fichier CSV ou via HuggingFace datasets.

        Pour les datasets HuggingFace (n° 2, 4, 5, 6, 12, 19), utilisez :
            from datasets import load_dataset
            dataset = load_dataset("nom_du_dataset")

        Conseil : inspectez les colonnes disponibles et la distribution des classes.
        """

        from datasets import load_dataset

        dataset= load_dataset("fancyzhx/dbpedia_14")
        train, test = pd.DataFrame(dataset['train']), pd.DataFrame(dataset['test'])
        data = pd.concat([train, test], axis=0)
        self.df = data.sample(250000, random_state=42)

        print(f"Colonnes du dataset : {list(self.df)}")
        print("\nCatégories disponibles :")
        print(self.df[self.label_col].value_counts())
    

    def clean_text(self, text: str) -> str:
        """
        Nettoie un texte brut :
        - Mise en minuscules
        - Suppression des URLs, chiffres, ponctuation
        - Suppression des espaces multiples

        Args:
            text : Texte brut à nettoyer

        Returns:
            Texte nettoyé
        """

        text = text.lower()
        text = re.sub(r'https?://\S+', ' ', text)
        text = re.sub(r"\b's\b", "", text)
        text = re.sub(r"\d+(?:[\.,]\d+)?", '[NUM]', text)
        text = re.sub(r"\p{Pd}", ' ', text)
        text = re.sub(r"[^\p{Latin}\s]", ' ', text)
        text = re.sub(r"\s+", ' ', text)
        text = re.sub(r"\bNUM(?:\s+NUM)+\b", "NUM", text)
        return text.strip()


    @lru_cache(maxsize=None)
    def __get_stopwords__(self, language):
        return set(stopwords.words(language))

    def remove_stopwords(self, text: str, language: str = "english") -> str:
        """
        Supprime les mots vides (stopwords) du texte.

        Utilisez nltk.corpus.stopwords ou spacy selon votre préférence.

        Args:
            text     : Texte déjà nettoyé
            language : Langue des stopwords ("english" ou "french")

        Returns:
            Texte sans stopwords
        """

        stops = self.__get_stopwords__(language)

        words = text.split()
        words = [w for w in words if w not in stops]
        text_clean = " ".join(words).strip()
        return text_clean


    def preprocess(self) -> tuple[list[str], list]:
        """
        Applique le pipeline de nettoyage complet sur toutes les entrées.

        Ordre : load → clean_text → remove_stopwords

        Returns:
            (texts_clean, labels) : listes de textes nettoyés et d'étiquettes
        """

        self.load()
        
        labels = list(self.df[self.label_col])
        texts_clean = list(self.df[self.text_col].apply(lambda s : self.remove_stopwords(self.clean_text(s), "english")))
        self.texts, self.labels = texts_clean, labels

        return (texts_clean, labels)



    def vectorize_tfidf(self, texts: list[str], max_features: int = 5000):
        """
        Vectorise les textes avec TF-IDF.

        Args:
            texts        : Liste de textes nettoyés
            max_features : Taille maximale du vocabulaire

        Returns:
            (matrix, vectorizer) : matrice TF-IDF sparse et l'objet TfidfVectorizer ajusté
        """

        tfidf = TfidfVectorizer(max_features = max_features)
        matrix = tfidf.fit_transform(texts)

        return (matrix, tfidf)


    def describe(self):
        """
        Affiche un résumé descriptif du dataset :
        - Nombre total de documents
        - Nombre de classes et distribution
        - Longueur moyenne des textes (en mots)
        - Exemples de textes par classe
        """
        data = self.df

        print(f"\nNombre total de documents : {len(data)}")
        print(f"\nNombre de classes : {data[self.label_col].nunique()}")
        print("\nDistributions :")
        print(data[self.label_col].value_counts())
        print(f"\nLongueur moyenne des textes : {(data[self.text_col].apply(lambda t : len(str(t).split()))).mean():.0f} mots")
        print("\nExemples de textes par classe : ")
        for label in data[self.label_col].unique():
            subset = list(data[data[self.label_col]==label][self.text_col].head(2))
            print("Label -> {} : Exemples -> {}".format(label, subset))



# ==============================================================
# 2. TOPIC MODELING
# ==============================================================

class TopicModeler:
    """
    Découvre des thèmes latents dans le corpus avec LDA.
    """

    def __init__(self, preprocessor: TextPreprocessor):
        """
        Args:
            preprocessor : Instance de TextPreprocessor déjà exécutée
        """
        self.preprocessor = preprocessor
        self.best_model   = None
        self.best_k       = None
        self.bow = CountVectorizer(max_features=3000, max_df=0.95, min_df=5)
        self.X, self.y = self.preprocessor.preprocess()

    def fit_lda(self, n_topics: int, max_iter: int = 20) -> LatentDirichletAllocation:
        """
        Entraîne un modèle LDA avec n_topics thèmes.

        Utilisez CountVectorizer (bag-of-words) pour LDA,
        pas TF-IDF (LDA fonctionne mieux avec des comptages bruts).

        Args:
            n_topics : Nombre de thèmes
            max_iter : Nombre d'itérations

        Returns:
            Modèle LDA entraîné
        """
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y, random_state=42, stratify=self.y, test_size=0.2)
        self.X_train_bow = self.bow.fit_transform(self.X_train)
        self.X_test_bow = self.bow.transform(self.X_test)

        lda = LatentDirichletAllocation(
            n_components= n_topics,
            learning_method='online',
            batch_size=256,
            learning_decay=0.7,
            random_state=42,
            max_iter= max_iter,
            n_jobs=-1
        )

        lda.fit(self.X_train_bow)
        print(f"\n=====Entrainement terminé avec n_topics = {n_topics}=====\n")
        return lda

    
    def select_best_k(self, k_values: list[int] = [5, 10, 15, 20]) -> int:
        """
        Évalue LDA pour chaque valeur de k et sélectionne la meilleure.

        Critère : perplexité (plus basse = meilleur ajustement) ou
                  score de log-vraisemblance.

        Trace un graphique k vs perplexité.
        Sauvegarde : figures/partie_c/lda_perplexite.png

        Returns:
            Valeur optimale de k
        """
        
        perplexs = []
        for k in k_values:
            perplexs.append(self.fit_lda(k, max_iter=5).perplexity(self.X_test_bow))
            print(f"\n=====Evaluation terminée pour k = {k}=====\n")

        plt.figure(figsize=(7, 4))
        plt.plot(k_values, perplexs, marker='o', color='steelblue', linewidth=2)
        plt.title('Perplexite selon le nombre de topics')
        plt.xlabel('Nombre de topics (K)')
        plt.ylabel('Perplexite')
        plt.xticks(k_values)
        plt.grid(True, alpha=0.3)
        plt.savefig("figures/partie_c/lda_perplexite.png")
        plt.close()

        self.best_k = k_values[perplexs.index(min(perplexs))]
        return self.best_k
    

    def display_topics(self, n_words: int = 10):
        """
        Affiche les n_words mots les plus représentatifs de chaque thème
        pour le meilleur modèle.

        Format attendu :
            Thème 1 : mot1, mot2, mot3, ...
            Thème 2 : mot4, mot5, mot6, ...

        Args:
            n_words : Nombre de mots à afficher par thème
        """
        self.best_model = self.fit_lda(self.best_k, max_iter=10)

        print('\n=== Mots cles par thème ===\n')
        for i in range(self.best_k):
            topic = self.best_model.components_[i]
            indexs = np.argsort(topic)[::-1][:n_words]
            mots = [self.bow.get_feature_names_out()[index] for index in indexs]
            mots_str = ', '.join([m for m in mots])
            print(f'Thème {i+1:2d} : {mots_str}')

    def assign_topics(self) -> pd.DataFrame:
        """
        Associe chaque document à son thème dominant.

        Returns:
            DataFrame avec colonnes : text, label (si dispo), dominant_topic, topic_score
        """

        text, label = self.X_test, self.y_test
        topic_matrix = self.best_model.transform(self.X_test_bow)
        dominant_topics = np.argmax(topic_matrix, axis = 1)
        topic_score = np.max(topic_matrix, axis=1) 

        output = pd.DataFrame({
            "text": text,
            "label": label,
            "dominant_topic": dominant_topics,
            "topic_score": topic_score
        })

        print('\n=====Thèmes assignés avec succès !=====\n')
        print(output.sample(10))
        return output



    def plot_topic_distribution(self):
        """
        Visualise la distribution des documents par thème dominant.

        Sauvegarde : figures/partie_c/lda_distribution_themes.png
        """

        src = self.assign_topics()
        counts = src['dominant_topic'].value_counts().sort_index()
        plt.figure(figsize=(7, 4))
        plt.bar(counts.index, counts.values, color='steelblue', edgecolor='black', alpha=0.8)
        plt.title('Distribution des documents par theme dominant')
        plt.xlabel('Themes')
        plt.ylabel('Count')
        plt.xticks(counts.index)
        plt.grid(True, alpha=0.3)
        plt.savefig("figures/partie_c/lda_distribution_themes.png")
        plt.close()
        print("\n=====Distribution ajoutée aux images=====\n")



    def run(self):
        """Lance le pipeline Topic Modeling complet."""
        print("=== C2. Topic Modeling ===")
        self.best_k = self.select_best_k([5, 10, 14, 20])
        print(f"  Meilleur k : {self.best_k}")
        self.display_topics()
        self.plot_topic_distribution()


# ==============================================================
# 3. CLASSIFICATION SUPERVISÉE
# ==============================================================

class TextClassifier:
    """
    Classifie les documents selon leurs étiquettes avec des modèles supervisés.
    """

    def __init__(self, preprocessor: TextPreprocessor):
        """
        Args:
            preprocessor : Instance de TextPreprocessor déjà exécutée
        """
        self.preprocessor = preprocessor
        self.results       = {}

    def split_data(self, test_size: float = 0.2, random_state: int = 42):
        """
        Divise les données en ensembles d'entraînement et de test.

        Args:
            test_size    : Proportion réservée au test (0.2 = 20%)
            random_state : Graine aléatoire pour la reproductibilité

        Returns:
            (X_train, X_test, y_train, y_test)
        """

        X, y= self.preprocessor.preprocess()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size= test_size, shuffle=True, stratify=y, random_state= random_state)
        print("\n=====Split éffectué=====\n")
        return (self.X_train, self.X_test, self.y_train, self.y_test)



    def train_naive_bayes(self, X_train, y_train):
        """
        Entraîne un classifieur Naive Bayes (MultinomialNB).

        Conseil : utilisez un Pipeline sklearn pour enchaîner
        vectorisation + classification.

        Returns:
            Pipeline entraîné
        """
        nb_pipeline = Pipeline([
            ("vectorizer", TfidfVectorizer(max_features=3000)),
            ("nb", MultinomialNB(alpha=1.0))
        ])
        nb_pipeline.fit(X_train, y_train)
        print("\n=====Naive Bayes entrainé=====\n")
        return nb_pipeline


    def train_logistic_regression(self, X_train, y_train):
        """
        Entraîne une régression logistique (LogisticRegression).

        Conseil : max_iter=1000 pour assurer la convergence.

        Returns:
            Pipeline entraîné
        """
        logreg_pipeline = Pipeline([
            ("vectorizer", TfidfVectorizer(max_features=3000)),
            ("logreg", LogisticRegression(C=0.01, random_state=42, max_iter=1000))
        ])
        logreg_pipeline.fit(X_train, y_train)
        print("\n=====Logistic Regression entrainé=====\n")
        return logreg_pipeline


    def train_svm(self, X_train, y_train):
        """
        Entraîne un SVM linéaire (LinearSVC).

        Returns:
            Pipeline entraîné
        """
        svc_pipeline = Pipeline([
            ("vectorizer", TfidfVectorizer(max_features=3000)),
            ("svc", LinearSVC(C=0.01, max_iter=2000, random_state=42))
        ])
        svc_pipeline.fit(X_train, y_train)
        print("\n=====SVM entrainé=====\n")
        return svc_pipeline


    def evaluate(self, model, X_test, y_test, model_name: str):
        """
        Évalue un modèle et affiche les métriques.

        Affiche :
        - Accuracy
        - F1-score macro et pondéré
        - Rapport de classification complet
        - Matrice de confusion (graphique)

        Sauvegarde : figures/partie_c/confusion_{model_name}.png

        Args:
            model      : Modèle entraîné
            X_test     : Données de test
            y_test     : Étiquettes réelles
            model_name : Nom du modèle (pour le titre et le nom de fichier)
        """

        y_pred = model.predict(X_test)
        print("\n====Évaluation====\n")
        print(f"Accuracy score : {accuracy_score(y_test, y_pred)}")
        print(f"F1-score macro : {f1_score(y_test, y_pred, average='macro')}")
        print(f"F1-score pondéré : {f1_score(y_test, y_pred, average='weighted')}")
        print("\n-----Rapport de classification complet-----\n")
        print(classification_report(y_test, y_pred))
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels= pd.Series(y_test).unique())
        fig, ax= plt.subplots(1, 1,figsize=(12, 6))
        disp.plot(cmap=plt.cm.Blues, ax= ax)
        fig.suptitle(f"Matrice de confusion de {model_name}")
        plt.tight_layout()
        plt.show()
        fig.savefig(f"figures/partie_c/confusion_{model_name}.png")
        plt.close()

        return None



    def compare_models(self):
        """
        Affiche un tableau comparatif des performances de tous les modèles
        entraînés (accuracy, F1-macro, F1-pondéré).

        Sauvegarde : figures/partie_c/comparaison_classifieurs.png
        """

        print("\n=====Analyse des performances en cours=====\n")
        data = {}
        models = [self.train_logistic_regression(self.X_train, self.y_train),
                  self.train_naive_bayes(self.X_train, self.y_train),
                  self.train_svm(self.X_train, self.y_train)]
        data["Accuracy"] = [accuracy_score(self.y_test, model.predict(self.X_test)) for model in models]
        data["f1_score_macro"] = [f1_score(self.y_test, model.predict(self.X_test), average='macro') for model in models]
        data["f1_score_weighted"] = [f1_score(self.y_test, model.predict(self.X_test), average='weighted') for model in models]
        labels= ["Logreg", "Naive Bayes", "SVM"]
        metrics= pd.DataFrame(data, index=labels)
        fig, axs= plt.subplots(figsize=(15, 6))
        sns.set_theme(style="white")
        ax = sns.heatmap(
            metrics,
            annot=True,  # Affiche les scores dans les cellules
            fmt=".4f",  # Format à 4 décimales
            cmap="coolwarm",  # Dégradé bleu (faible) à rouge (fort)
            vmin=0.0,
            vmax=1.0,  # Fixe l'échelle entre 0 et 1
            linewidths=0.5,  # Ligne de séparation des cellules
            cbar_kws={"label": "Score"},
            ax= axs
        )
        fig.suptitle(
        "Comparaison des Performances des Modèles", fontsize=14, weight="bold")
        ax.set_ylabel("Modèles", fontsize=12)
        ax.set_xlabel("Métriques", fontsize=12)
        plt.tight_layout()
        fig.savefig("figures/partie_c/comparaison_classifieurs.png")
        print("\n=====Analyse terminée=====\n")
        print("\nRésultats en image sauvegardés=====\n")
        plt.close()

        return None


    def run(self):
        """Lance le pipeline Classification complet."""
        print("=== C3. Classification supervisée ===")
        X_train, X_test, y_train, y_test = self.split_data()
        print(f"  Train : {len(X_train)} docs | Test : {len(X_test)} docs")

        for name, trainer in [
            ("Naive Bayes",          self.train_naive_bayes),
            ("Régression Logistique", self.train_logistic_regression),
            ("SVM Linéaire",          self.train_svm),
        ]:
            print(f"\n  Entraînement : {name}")
            model = trainer(X_train, y_train)
            self.evaluate(model, X_test, y_test, model_name=name)

        self.compare_models()


# ==============================================================
# 4. CLUSTERING
# ==============================================================

class TextClusterer:
    """
    Regroupe les documents par similarité sans utiliser les étiquettes.
    """

    def __init__(self, preprocessor: TextPreprocessor):
        """
        Args:
            preprocessor : Instance de TextPreprocessor déjà exécutée
        """
        self.preprocessor = preprocessor
        self.X = None
        self.y = None
        self.X_tfidf = None
        self.vectorizer = None
        self._prepare_data()

    def _prepare_data(self):
        """Prépare les données vectorisées avec TF-IDF."""
        self.X, self.y = self.preprocessor.preprocess()[0][:5000], self.preprocessor.preprocess()[1][:5000]
        self.X_tfidf, self.vectorizer = self.preprocessor.vectorize_tfidf(self.X, max_features=3000)
        print("\n=====Données préparées pour le clustering=====\n")

    def find_optimal_k(self, k_range: range = range(2, 11)) -> int:
        """
        Détermine le nombre optimal de clusters avec :
        - La méthode du coude (inertie de K-Means)
        - Le score de silhouette

        Trace les deux graphiques.
        Sauvegarde : figures/partie_c/kmeans_coude.png
                     figures/partie_c/kmeans_silhouette.png

        Returns:
            Valeur de k recommandée
        """
        inertias = []
        silhouette_scores = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(self.X_tfidf)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.X_tfidf, labels))
            print(f"\n=====Entrainement terminé pour k = {k}=====\n")
        
        # Graphique du coude
        plt.figure(figsize=(7, 4))
        plt.plot(k_range, inertias, marker='o', color='steelblue', linewidth=2)
        plt.title('Méthode du coude - Inertie vs Nombre de clusters')
        plt.xlabel('Nombre de clusters (K)')
        plt.ylabel('Inertie')
        plt.xticks(k_range)
        plt.grid(True, alpha=0.3)
        plt.savefig("figures/partie_c/kmeans_coude.png")
        plt.close()
        
        # Graphique de silhouette
        plt.figure(figsize=(7, 4))
        plt.plot(k_range, silhouette_scores, marker='s', color='coral', linewidth=2)
        plt.title('Score de silhouette vs Nombre de clusters')
        plt.xlabel('Nombre de clusters (K)')
        plt.ylabel('Score de silhouette')
        plt.xticks(k_range)
        plt.grid(True, alpha=0.3)
        plt.savefig("figures/partie_c/kmeans_silhouette.png")
        plt.close()
        
        # Recommander k optimal basé sur silhouette score
        optimal_k = k_range[np.argmax(silhouette_scores)]
        print(f"\n=====k optimal sélectionné : {optimal_k} (basé sur silhouette)=====\n")
        return optimal_k

    def kmeans_clustering(self, n_clusters: int) -> np.ndarray:
        """
        Applique K-Means avec n_clusters clusters.

        Args:
            n_clusters : Nombre de clusters

        Returns:
            Tableau des étiquettes de clusters pour chaque document
        """
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(self.X_tfidf)
        print(f"\n=====K-Means complété avec {n_clusters} clusters=====\n")
        return labels

    def hierarchical_clustering(self, n_clusters: int):
        """
        Applique le clustering hiérarchique agglomératif.

        Trace le dendrogramme (sur un sous-échantillon si le corpus est large).
        Sauvegarde : figures/partie_c/dendrogramme.png

        Args:
            n_clusters : Nombre de clusters finaux

        Returns:
            Tableau des étiquettes de clusters
        """
        from scipy.cluster.hierarchy import dendrogram, linkage
        
        # Utiliser un sous-échantillon pour le dendrogramme si corpus trop large
        sample_size = min(1000, len(self.X))
        if len(self.X) > sample_size:
            indices = np.random.choice(len(self.X), sample_size, replace=False)
            X_sample = self.X_tfidf[indices]
        else:
            X_sample = self.X_tfidf
        
        # Calculer la matrice de liaison (linkage)
        linkage_matrix = linkage(X_sample.toarray() if hasattr(X_sample, 'toarray') else X_sample, 
                                 method='ward')
        
        # Tracer le dendrogramme
        plt.figure(figsize=(12, 6))
        dendrogram(linkage_matrix, truncate_mode='lastp', p=30)
        plt.title('Dendrogramme du Clustering Hiérarchique')
        plt.xlabel('Clusters')
        plt.ylabel('Distance')
        plt.savefig("figures/partie_c/dendrogramme.png")
        plt.close()
        
        # Appliquer le clustering hiérarchique sur l'ensemble complet
        hc = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
        labels = hc.fit_predict(self.X_tfidf.toarray())
        print(f"\n=====Clustering hiérarchique complété avec {n_clusters} clusters=====\n")
        return labels

    def reduce_dimensions(self, method: str = "pca") -> np.ndarray:
        """
        Réduit les données en 2 dimensions pour la visualisation.

        Args:
            method : "pca" (rapide) ou "tsne" (plus précis, plus lent)

        Returns:
            Tableau numpy de forme (n_docs, 2)
        """
        if method == "pca":
            reducer = PCA(n_components=2, random_state=42)
            X_reduced = reducer.fit_transform(self.X_tfidf)
            print(f"\n=====PCA : {reducer.explained_variance_ratio_.sum():.2%} variance expliquée=====\n")
        elif method == "tsne":
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(self.X)//100))
            X_reduced = reducer.fit_transform(self.X_tfidf.toarray() if hasattr(self.X_tfidf, 'toarray') else self.X_tfidf)
            print(f"\n=====t-SNE : réduction terminée=====\n")
        else:
            raise ValueError("method doit être 'pca' ou 'tsne'")
        
        return X_reduced

    def plot_clusters_2d(self, labels: np.ndarray, method: str = "pca", title: str = ""):
        """
        Visualise les clusters en 2D avec les couleurs des clusters.
        Si les vraies étiquettes sont disponibles, les superpose pour comparaison.

        Sauvegarde : figures/partie_c/clusters_2d_{method}.png

        Args:
            labels : Étiquettes de clusters
            method : Méthode de réduction utilisée ("pca" ou "tsne")
            title  : Titre du graphique
        """
        X_reduced = self.reduce_dimensions(method=method)
        
        fig, axs = plt.subplots(1, 2, figsize=(16, 6))
        
        # Graphique 1 : Clusters trouvés
        scatter1 = axs[0].scatter(X_reduced[:, 0], X_reduced[:, 1], 
                                   c=labels, cmap='viridis', alpha=0.6, s=30)
        axs[0].set_title(f'{title} - Clusters détectés')
        axs[0].set_xlabel(f'{method.upper()} Composante 1')
        axs[0].set_ylabel(f'{method.upper()} Composante 2')
        plt.colorbar(scatter1, ax=axs[0], label='Cluster')
        
        # Graphique 2 : Vraies étiquettes (si disponibles)
        scatter2 = axs[1].scatter(X_reduced[:, 0], X_reduced[:, 1], 
                                   c=self.y, cmap='plasma', alpha=0.6, s=30)
        axs[1].set_title(f'{title} - Vraies étiquettes')
        axs[1].set_xlabel(f'{method.upper()} Composante 1')
        axs[1].set_ylabel(f'{method.upper()} Composante 2')
        plt.colorbar(scatter2, ax=axs[1], label='Label réel')
        
        fig.suptitle(f'{title} ({method.upper()})', fontsize=14, weight='bold')
        plt.tight_layout()
        plt.savefig(f"figures/partie_c/clusters_2d_{method}.png")
        plt.close()
        print(f"\n=====Graphique sauvegardé : clusters_2d_{method}.png=====\n")

    def cluster_top_words(self, labels: np.ndarray, n_words: int = 10):
        """
        Pour chaque cluster, affiche les mots les plus fréquents.
        Cela permet d'interpréter ce que représente chaque cluster.

        Args:
            labels  : Étiquettes de clusters
            n_words : Nombre de mots à afficher par cluster
        """
        print('\n=== Mots les plus fréquents par cluster ===\n')
        
        # Obtenir les noms des features (mots)
        feature_names = self.vectorizer.get_feature_names_out()
        
        for cluster_id in np.unique(labels):
            # Sélectionner les documents du cluster
            cluster_mask = labels == cluster_id
            cluster_tfidf = self.X_tfidf[cluster_mask]
            
            # Calculer la somme TF-IDF par mot dans le cluster
            word_scores = np.asarray(cluster_tfidf.mean(axis=0)).flatten()
            
            # Obtenir les n_words meilleurs mots
            top_indices = np.argsort(word_scores)[::-1][:n_words]
            top_words = [feature_names[i] for i in top_indices]
            
            words_str = ', '.join(top_words)
            print(f'Cluster {cluster_id:2d} : {words_str}')

    def run(self):
        """Lance le pipeline Clustering complet."""
        print("=== C4. Clustering ===")

        optimal_k = self.find_optimal_k()
        print(f"  k optimal : {optimal_k}")

        print("  K-Means...")
        km_labels = self.kmeans_clustering(optimal_k)
        self.plot_clusters_2d(km_labels, method="pca", title="K-Means (PCA)")

        print("  Clustering hiérarchique...")
        hc_labels = self.hierarchical_clustering(optimal_k)
        self.plot_clusters_2d(hc_labels, method="pca", title="Hiérarchique (PCA)")

        print("  Mots représentatifs par cluster :")
        self.cluster_top_words(km_labels)


# ==============================================================
# POINT D'ENTRÉE
# ==============================================================

if __name__ == "__main__":

    # 1. Prétraitement
    prep = TextPreprocessor(
        dataset_path=DATASET_PATH,
        text_col=TEXT_COLUMN,
        label_col=LABEL_COLUMN,
    )
    prep.preprocess()
    prep.describe()

    '''# 2. Topic Modeling
    tm = TopicModeler(prep)
    tm.run()

    # 3. Classification
    clf = TextClassifier(prep)
    clf.run()'''

    # 4. Clustering
    clt = TextClusterer(prep)
    clt.run()
