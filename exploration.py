"""
Partie B — Exploration statistique du lexique Sara.

Complétez chaque méthode de la classe SaraExplorer.
Chaque méthode doit afficher ses résultats (print) ET
sauvegarder les graphiques dans le dossier figures/.

Bibliothèques : pandas, matplotlib, seaborn, wordcloud
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class SaraExplorer:
    """
    Analyse statistique et visualisation du lexique multilingue Sara.
    Utilise le format large (sara_wide.csv) comme source principale.
    """

    # Noms complets des dialectes (pour les graphiques)
    LANG_NAMES = {
        "Beb": "Bebote",   "Bd": "Bediondo", "Db": "Daba",
        "Gor": "Gor",      "Gu": "Gulay",    "KbN": "Kaba_Na",
        "Kbb": "Kaba",     "Lk": "Laka",     "Mb": "Mbay",
        "Mo":  "Mango",    "Nar": "Nar",      "Ngb": "Ngambay",
        "Sr":  "Sar",      "NgT": "Ngam",
    }

    def __init__(self, wide_csv: str, long_csv: str, figures_dir: str = "figures/"):
        """
        Args:
            wide_csv    : Chemin vers sara_wide.csv
            long_csv    : Chemin vers sara_long.csv
            figures_dir : Dossier de sauvegarde des graphiques
        """
        self.df_wide = pd.read_csv(wide_csv, encoding="utf-8-sig")
        self.df_long = pd.read_csv(long_csv, encoding="utf-8-sig")
        self.figures_dir = Path(figures_dir)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

        # Colonnes correspondant aux dialectes (tout sauf french_term)
        self.lang_cols = [c for c in self.df_wide.columns if c != "french_term"]

    # ------------------------------------------------------------------
    # B1. Statistiques de base
    # ------------------------------------------------------------------

    def basic_stats(self) -> dict:
        """
        Calcule et affiche les statistiques fondamentales :
        - Nombre de termes français uniques
        - Nombre total de paires de traduction
        - Nombre de paires par dialecte
        - Taux de couverture par dialecte (% de termes traduits)

        Returns:
            Dictionnaire avec les métriques calculées.
        """
        stats = {}

        # Nombre de termes français uniques
        nb_french_terms = len(self.df_wide)
        stats["nb_french_terms"] = nb_french_terms
        print(f"Nombre de termes français uniques : {nb_french_terms}")

        # Nombre total de paires de traduction
        total_pairs = 0
        dialect_pairs = {}

        for lang in self.lang_cols:
            # Compter les traductions non-NaN pour chaque dialecte
            pairs = self.df_wide[lang].notna().sum()
            dialect_pairs[lang] = pairs
            total_pairs += pairs

        stats["total_pairs"] = total_pairs
        print(f"Nombre total de paires de traduction : {total_pairs}")

        print("\nNombre de paires par dialecte :")
        for lang, pairs in sorted(dialect_pairs.items(), key=lambda x: x[1], reverse=True):
            coverage_pct = (pairs / nb_french_terms) * 100
            print(f"  {self.LANG_NAMES[lang]:12} ({lang:3}): {pairs:4} paires ({coverage_pct:5.1f}%)")
            stats[f"{lang}_pairs"] = pairs
            stats[f"{lang}_coverage"] = coverage_pct

        return stats

    # ------------------------------------------------------------------
    # B2. Analyse du vocabulaire
    # ------------------------------------------------------------------

    def coverage_analysis(self) -> pd.DataFrame:
        """
        Pour chaque terme français, calcule le nombre de dialectes
        dans lesquels il est traduit.

        Affiche :
        - Les 20 termes présents dans le plus grand nombre de dialectes
        - Les 20 termes présents dans le plus petit nombre de dialectes
        - Les termes présents dans TOUS les dialectes (s'ils existent)

        Returns:
            DataFrame avec les colonnes : french_term, nb_dialectes
        """
        # Calculer le nombre de dialectes pour chaque terme
        coverage = []
        for idx, row in self.df_wide.iterrows():
            nb_dialects = row[self.lang_cols].notna().sum()
            coverage.append({
                "french_term": row["french_term"],
                "nb_dialectes": nb_dialects
            })

        df_coverage = pd.DataFrame(coverage)
        df_coverage = df_coverage.sort_values("nb_dialectes", ascending=False)

        # Termes dans TOUS les dialectes
        max_dialects = len(self.lang_cols)
        all_dialects = df_coverage[df_coverage["nb_dialectes"] == max_dialects]
        print(f"Termes présents dans TOUS les dialectes ({max_dialects}) : {len(all_dialects)}")
        if len(all_dialects) > 0:
            print("  " + ", ".join(all_dialects["french_term"].head(10).tolist()))
            if len(all_dialects) > 10:
                print(f"  ... et {len(all_dialects) - 10} autres")

        # Top 20 termes les plus couverts
        print("\nTop 20 termes présents dans le plus grand nombre de dialectes :")
        top_20 = df_coverage.head(20)
        for idx, row in top_20.iterrows():
            print(f"  {row['french_term']:30} : {row['nb_dialectes']:2} dialectes")

        # Top 20 termes les moins couverts
        print("\nTop 20 termes présents dans le plus petit nombre de dialectes :")
        bottom_20 = df_coverage.tail(20)
        for idx, row in bottom_20.iterrows():
            print(f"  {row['french_term']:30} : {row['nb_dialectes']:2} dialectes")

        return df_coverage

    def word_length_stats(self) -> pd.DataFrame:
        """
        Pour chaque dialecte, calcule des statistiques sur la longueur
        des mots (en nombre de caractères) :
        - Moyenne, médiane, minimum, maximum, écart-type

        Comparez également avec la longueur des termes français.

        Returns:
            DataFrame avec une ligne par dialecte et les statistiques.
        """
        stats_list = []

        # Statistiques pour le français
        french_lengths = self.df_wide["french_term"].str.len()
        stats_list.append({
            "dialecte": "French",
            "code": "FR",
            "moyenne": french_lengths.mean(),
            "mediane": french_lengths.median(),
            "min": french_lengths.min(),
            "max": french_lengths.max(),
            "ecart_type": french_lengths.std()
        })

        # Statistiques pour chaque dialecte
        for lang in self.lang_cols:
            # Extraire les longueurs des mots non-NaN
            lengths = self.df_wide[lang].dropna().str.len()
            if len(lengths) > 0:
                stats_list.append({
                    "dialecte": self.LANG_NAMES[lang],
                    "code": lang,
                    "moyenne": lengths.mean(),
                    "mediane": lengths.median(),
                    "min": lengths.min(),
                    "max": lengths.max(),
                    "ecart_type": lengths.std()
                })

        df_stats = pd.DataFrame(stats_list)
        df_stats = df_stats.sort_values("moyenne", ascending=False)

        print("Statistiques de longueur des mots (en caractères) :")
        print(df_stats.to_string(index=False))

        return df_stats

    # ------------------------------------------------------------------
    # B3. Visualisations
    # ------------------------------------------------------------------

    def plot_pairs_per_dialect(self):
        """
        Crée un diagramme en barres horizontales du nombre de paires
        de traduction par dialecte, trié du plus au moins représenté.

        Sauvegarde : figures/paires_par_dialecte.png
        """
        # Compter les paires par dialecte
        pairs = []
        for lang in self.lang_cols:
            count = self.df_wide[lang].notna().sum()
            pairs.append((self.LANG_NAMES[lang], count))

        pairs.sort(key=lambda x: x[1], reverse=True)
        dialects, counts = zip(*pairs)

        # Créer le graphique
        plt.figure(figsize=(10, 6))
        plt.barh(dialects, counts, color="steelblue")
        plt.xlabel("Nombre de paires de traduction")
        plt.ylabel("Dialecte")
        plt.title("Nombre de paires de traduction par dialecte")
        plt.tight_layout()
        plt.savefig(self.figures_dir / "paires_par_dialecte.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("✓ Sauvegardé : paires_par_dialecte.png")

    def plot_coverage_heatmap(self, sample_size: int = 100):
        """
        Crée une carte de chaleur (heatmap) montrant la présence (1)
        ou l'absence (0) de traduction pour un échantillon de termes
        français (lignes) × dialectes (colonnes).

        Conseil : limitez à sample_size termes pour la lisibilité.

        Sauvegarde : figures/heatmap_couverture.png
        """
        # Sélectionner un échantillon
        df_sample = self.df_wide.sample(n=min(sample_size, len(self.df_wide)), random_state=42)

        # Créer une matrice binaire (1 si traduction existe, 0 sinon)
        heatmap_data = df_sample[self.lang_cols].notna().astype(int)

        # Renommer les colonnes avec les noms complets
        heatmap_data.columns = [self.LANG_NAMES[col] for col in heatmap_data.columns]

        # Créer la heatmap
        plt.figure(figsize=(12, 10))
        sns.heatmap(heatmap_data, cmap="RdYlGn", cbar_kws={"label": "Traduction présente"},
                    xticklabels=True, yticklabels=False)
        plt.title(f"Couverture des traductions (échantillon de {len(df_sample)} termes)")
        plt.xlabel("Dialecte")
        plt.ylabel("Termes français")
        plt.tight_layout()
        plt.savefig(self.figures_dir / "heatmap_couverture.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("✓ Sauvegardé : heatmap_couverture.png")

    def plot_word_length_boxplot(self, dialects: list[str] = None):
        """
        Crée un boxplot comparant la distribution de la longueur des
        mots pour plusieurs dialectes et pour le français.

        Args:
            dialects : Liste de codes de dialectes à afficher.
                       Par défaut : les 5 premiers.

        Sauvegarde : figures/longueur_mots_boxplot.png
        """
        if dialects is None:
            dialects = self.lang_cols[:5]

        # Préparer les données pour le boxplot
        data_for_plot = []
        labels = []

        # Ajouter le français
        french_lengths = self.df_wide["french_term"].str.len().values
        data_for_plot.append(french_lengths)
        labels.append("French")

        # Ajouter chaque dialecte
        for lang in dialects:
            lengths = self.df_wide[lang].dropna().str.len().values
            data_for_plot.append(lengths)
            labels.append(self.LANG_NAMES[lang])

        # Créer le boxplot
        plt.figure(figsize=(12, 6))
        plt.boxplot(data_for_plot, labels=labels)
        plt.ylabel("Longueur (nombre de caractères)")
        plt.title("Distribution de la longueur des mots par dialecte")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(self.figures_dir / "longueur_mots_boxplot.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("✓ Sauvegardé : longueur_mots_boxplot.png")

    def plot_wordcloud(self, dialect_code: str):
        """
        Crée un nuage de mots pour le dialecte spécifié.

        Args:
            dialect_code : Code du dialecte (ex. "Mb" pour Mbay)

        Sauvegarde : figures/wordcloud_{dialect_code}.png
        """
        from wordcloud import WordCloud

        # Récupérer les mots du dialecte
        words = self.df_wide[dialect_code].dropna()
        if len(words) == 0:
            print(f"⚠ Aucun mot pour le dialecte {dialect_code}")
            return

        # Créer le texte pour le nuage
        text = " ".join(words.values)

        # Générer le nuage de mots
        wordcloud = WordCloud(width=1200, height=600, background_color="white",
                              collocations=False).generate(text)

        # Afficher et sauvegarder
        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Nuage de mots - {self.LANG_NAMES[dialect_code]}")
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"wordcloud_{dialect_code}.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"✓ Sauvegardé : wordcloud_{dialect_code}.png")

    # ------------------------------------------------------------------
    # Méthode principale
    # ------------------------------------------------------------------

    def run(self):
        """
        Exécute l'exploration complète dans l'ordre :
        1. Statistiques de base
        2. Analyse de couverture
        3. Statistiques de longueur
        4. Graphiques
        """
        print("=== B1. Statistiques de base ===")
        self.basic_stats()

        print("\n=== B2. Couverture ===")
        self.coverage_analysis()

        print("\n=== B2. Longueur des mots ===")
        self.word_length_stats()

        print("\n=== B3. Visualisations ===")
        self.plot_pairs_per_dialect()
        self.plot_coverage_heatmap()
        self.plot_word_length_boxplot()

        # Générez des nuages de mots pour au moins 2 dialectes
        self.plot_wordcloud("Mb")   # Mbay
        self.plot_wordcloud("Ngb")  # Ngambay

        print(f"\nGraphiques sauvegardés dans : {self.figures_dir.resolve()}")


# ------------------------------------------------------------------
# Point d'entrée
# ------------------------------------------------------------------

if __name__ == "__main__":
    explorer = SaraExplorer(
        wide_csv="data/sara_wide.csv",
        long_csv="data/sara_long.csv",
        figures_dir="figures/",
    )
    explorer.run()
