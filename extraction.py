"""
Partie A — Extraction du lexique Sara depuis le PDF.

Complétez chaque méthode de la classe SaraExtractor.
Ne modifiez pas les signatures des méthodes ni les noms des fichiers de sortie.

Bibliothèques suggérées : pdfplumber, pdfminer.six, pandas, re, pathlib
"""

import re
from pathlib import Path

import pandas as pd
import pymupdf

# Codes des 14 dialectes Sara et leurs noms complets
SARA_LANGS = {
    "Beb": "Bebote",
    "Bd":  "Bediondo",
    "Db":  "Daba",
    "Gor": "Gor",
    "Gu":  "Gulay",
    "KbN": "Kaba_Na",
    "Kbb": "Kaba",
    "Lk":  "Laka",
    "Mb":  "Mbay",
    "Mo":  "Mango",
    "Nar": "Nar",
    "Ngb": "Ngambay",
    "Sr":  "Sar",
    "NgT": "Ngam",
}


class SaraExtractor:
    """
    Extrait les données du fichier SaraLanguagesLexicon.pdf et
    produit trois formats de fichiers CSV.
    """

    def __init__(self, pdf_path: str, output_dir: str = "data/"):
        """
        Initialise l'extracteur.

        Args:
            pdf_path   : Chemin vers le fichier SaraLanguagesLexicon.pdf
            output_dir : Dossier de sortie pour les fichiers CSV
        """
        self.pdf_path   = Path(pdf_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Sera rempli après l'appel à extract()
        self.raw_rows: list[dict] = []

    # ------------------------------------------------------------------
    # Méthode 1 : lecture du PDF
    # ------------------------------------------------------------------

    def extract(self) -> list[dict]:
        """
        Lit le PDF page par page et extrait toutes les paires
        (terme_français, code_dialecte, mot_sara).

        Conseils :
        - Chaque page est divisée en deux colonnes. Pensez à séparer
          la partie gauche et la partie droite avant de parser.
        - Une entrée se compose d'une ligne de terme français suivie
          d'une ou plusieurs lignes du type : Mb=mot Gor=mot Sr=mot …
        - Ignorez les numéros de page, titres et lignes vides.

        Returns:
            Liste de dicts, chacun ayant la structure :
            {"french_term": str, "Mb": str, "Gor": str, ...}
            (seuls les dialectes présents sont inclus pour chaque terme)
        """
        doc = pymupdf.open("C:/TEXT_MINING_TETTEH ASSIAKOLEY_CLEMENT/SaraLanguagesLexicon.pdf")
        corpus = ""
        pages = doc[10:77]

        for page in pages:
            texts = [block[4] for block in page.get_text("blocks")]
            data = [text for text in texts if "Français" not in text and text.strip().isdigit()== False]
            for text in data:
                corpus += text

        mapping_table = {
            # ── Voyelle ḭ (i avec tilde souscrit) ────────────────────────
            "\u00BF": "\u1E2D",            # ¿ → ḭ  (i with tilde below)
            "\u0192": "\u1E2D\u0301",     # ƒ → ḭ́  (i with tilde below + acute)
            "\u00A1": "\u1E2D\u0301",     # ¡ → ḭ́  (i with tilde below + acute)

            # ── Schwa ə̄ / ə̰̀ / ə́ ────────────────────────────────────────
            "\u00F0": "\u0259\u0304",            # ð → ə̄  (schwa + macron)
            "\u00E6": "\u0259\u0304",            # æ → ə̄  (schwa + macron)
            "\u00D0": "\u0259\u0300\u0330",     # Ð → ə̰̀  (schwa + grave + creaky)
            "\u00C9": "\u0259\u0301",            # É → ə́  (schwa + acute)

            # ── Voyelle ō / o ────────────────────────────────────────────
            "\u00C7": "\u006F",   # Ç → o
            "\u00F6": "\u014D",   # ö → ō  (o with macron)
            "\u00C5": "\u006F",   # Å → o
            "\u00A2": "\u0303",   # ¢ → ̃  (combining tilde — nasalisation)
            # Guide p.7 : « heavily nasalized 'ê' » = marque de nasalisation
            # Toujours après une voyelle 'o' : Å¢ → õ, Ç¢ → õ
            # Note: ç→ō déplacé vers SARA_WORD_MAP (conflit français)

            # ── Voyelle ù ────────────────────────────────────────────────
            "\u201C": "\u00F9",   # " → ù
            "\u00F8": "\u00F9",   # ø → ù

            # ── Consonne ᶉ (r rétroflexe) / r ───────────────────────────
            "\u00AE": "\u1D89",   # ® → ᶉ  (r rétroflexe — vibrante rétroflexe,
                                #        Fournier 1970: "la pointe de la langue
                                #        légèrement retournée bat contre la
                                #        partie postérieure des alvéoles")
            "\u00B1": "\u0072",   # ± → r  (r simple — battue alvéolaire)
            "\u00A9": "\u0072",   # © → r  (r simple)

            # ── Voyelle á̰ ────────────────────────────────────────────────
            "\u00BC": "\u00E1\u0330",  # ¼ → á̰  (a acute + creaky voice)

            # ── ɨ̄ / ̄a (combining macron) ───────────────────────────────
            "\u00BA": "\u0101",        # º → ā  (a with macron — pré-composé)
            # CORRECTION : avant º→̄a plaçait le macron AVANT le 'a',
            # l'attachant au caractère précédent (ex: d̄a au lieu de dā).
            # Le glyphe SaraFont en position º affiche visuellement ā.
            "\u00B8": "\u0268\u0304",  # ¸ → ɨ̄  (i barred + macron)

            # ── Voyelle è ────────────────────────────────────────────────
            "\u0178": "\u00E8",   # Ÿ → è

            # ── Ligatures æ / œ ─────────────────────────────────────────
            "\u00C6": "\u00E6",   # Æ → æ  (ae ligature minuscule)
            "\u0152": "\u0153",   # Œ → œ  (oe ligature minuscule)

            # ── Consonne n / ñ ──────────────────────────────────────────
            "\u00B5": "\u006E",   # µ → n
            "\u00D1": "\u006E",   # Ñ → n
            "\u00BE": "\u0303",   # ¾ → ̃  (combining tilde — nasalisation)
            # Guide p.7 : « heavily nasalized 'u' » = marque de nasalisation
            # Toujours après une voyelle 'u' : ù¾ → ù̃=ũ̀, ṵ̄¾ → ṵ̄̃

            # ── Epsilon ɛ (e ouvert) ─────────────────────────────────────
            "\u2122": "\u025B",   # ™ → ɛ

            # ── Voyelle longue ī ────────────────────────────────────────
            "\u00AC": "\u012B",   # ¬ → ī  (i with macron)
            # Note: ï→ī déplacé vers SARA_WORD_MAP (conflit français)

            # ── Voyelle à ────────────────────────────────────────────────
            "\u00BD": "\u0303",   # ½ → ̃  (combining tilde — nasalisation)
            # Guide p.7 : « heavily nasalized 'a' » = marque de nasalisation
            # Toujours après une voyelle 'a' : º½ → ā̃=ã̄, ª½ → à̃=ã̀
            "\u00AA": "\u00E0",   # ª → à

            # ── Consonne m ───────────────────────────────────────────────
            "\u00AB": "\u006D",   # « → m
            "\u00BB": "\u006D",   # » → m

            # ── Semi-voyelle w / w̄ ──────────────────────────────────────
            "\u20AC": "\u0077",         # € → w
            "\u00DB": "\u0077\u0304",   # Û → w̄  (w + macron)

            # ── Voyelle longue ā / ē / ū ────────────────────────────────
            "\u00E4": "\u0101",   # ä → ā  (a with macron)
            "\u00EB": "\u0113",   # ë → ē  (e with macron)
            "\u00FC": "\u016B",   # ü → ū  (u with macron)

            # ── Voyelle ɨ (i barré) ─────────────────────────────────────
            "\u2021": "\u0268",   # ‡ → ɨ

            # ── Voyelle ɔ / ɔ̄ ──────────────────────────────────────────
            # Note: ô→ɔ, î→ɔ̄ déplacés vers SARA_WORD_MAP (conflit français)

            # ── Consonne implosive ɓ / ɗ ────────────────────────────────
            "\u00DF": "\u0253",   # ß → ɓ  (implosive bilabiale)
            "\u00F7": "\u0257",   # ÷ → ɗ  (implosive alvéolaire)

            # ── Nasale palatale ɲ ───────────────────────────────────────
            "\u2026": "\u0272",   # … → ɲ  (palatal nasal)

            # ── Ton aigu é ──────────────────────────────────────────────
            "\u00CF": "\u00E9",   # Ï → é

            # ── Consonne ṵ̄ / ĺ ─────────────────────────────────────────
            "\u00A6": "\u1E75\u0304",   # ¦ → ṵ̄  (u with tilde below + macron)
            "\u2022": "\u013A",         # • → ĺ  (l with acute)
            "\u00A3": "\u013A",         # £ → ĺ
            "\u00A5": "\u013A",         # ¥ → ĺ

            # ── Caractères complémentaires (ancien mapping) ──────────────
            "\u00D5": "\u0254",         # Õ → ɔ  (open o — 1130+ occurrences)
            # Note: û→ū déplacé vers SARA_WORD_MAP (conflit français)
            "\u00F1": "\u014B",         # ñ → ŋ  (velar nasal)
            "\u00FF": "\u0079",         # ÿ → y  (glide finale)
            "\u00FE": "\u0113",         # þ → ē  (e with macron — e long)
            "\u00C8": "\u025B\u0300",   # È → ɛ̀  (epsilon + grave accent)
            "\u00FD": "\u0268\u0330",   # ý → ɨ̰  (i barred + creaky voice)
            "\u00CA": "\u0294",         # Ê → ʔ  (glottal stop)
            "\u017D": "\u0063",         # Ž → c  (occlusive palatale sourde)
            # Guide p.6 : « pronounced like the 'ch' in English 'cheese' »
            # Comparaison croisée : Ž en Laka correspond à 't' dans les
            # autres dialectes (casser: Lk=cèdɔ vs Beb=tə̄tɔ, etc.)
            # En Sara, ce son est une occlusive palatale /c/.
            "\u0160": "\u0268",         # Š → ɨ  (i barred)
            "\u2039": "\u0268",         # ‹ → ɨ  (i barred)
            "\u00DC": "\u016B",         # Ü → ū  (u with macron — U long)
            "\u00CB": "\u0113",         # Ë → ē  (e with macron — E long)
            "\u00D8": "\u0079",         # Ø → y  (semi-voyelle)
            "\u00DE": "\u0294",         # Þ → ʔ  (glottal stop)
            "\u00B2": "\u0259",         # ² → ə  (schwa)
            "\u00A8": "\u025B",         # ¨ → ɛ  (epsilon — e ouvert)
            "\u00F5": "\u0303",   # õ → ̃  (combining tilde — nasalisation)
            # Guide p.7 : « heavily nasalized 'e' » = marque de nasalisation
            # Toujours après une voyelle 'e' : þõ → ē̃=ẽ̄, Ÿõ → è̃=ẽ̀
            "\u00AF": "\u02D0",         # ¯ → ː  (marque de longueur)
            "\u00B0": "\u02D0",         # ° → ː  (marque de longueur)
        }
        table = str.maketrans(mapping_table)

        data = []
        entree_courante = None
        derniere_langue = None

        for ligne in corpus.split("\n"):
            # On ignore les lignes complètement vides
            if not ligne.strip():
                continue
                
            # Si la ligne ne commence pas par un espace, il s'agit d'un nouveau terme en français
            if not ligne[0].isspace():
                # Si une entrée était déjà en cours de traitement, on l'ajoute aux résultats
                if entree_courante is not None:
                    data.append(entree_courante)
                    
                # Initialisation de la nouvelle structure pour le terme courant
                entree_courante = {"french_term": ligne.strip()}
                derniere_langue = None
            else:
                # Il s'agit d'une ligne de traductions (indentée)
                if entree_courante is None:
                    continue  # Sécurité au cas où le fichier commencerait anormalement
                    
                # Les paires Langue=Valeur sont séparées par des deux-points ':'
                elements = ligne.split(':')
                for elem in elements:
                    elem = elem.strip()
                    if not elem:
                        continue
                    
                    if '=' in elem:
                        # Séparation du code de la langue et de sa traduction
                        langue, valeur = elem.split('=', 1)
                        langue = langue.strip()
                        valeur = valeur.strip().translate(table)
                            
                        # Ajout au dictionnaire de l'entrée courante
                        entree_courante[langue] = valeur
                        derniere_langue = langue
                    else:
                        # Gestion des cas particuliers de retours à la ligne ou de valeurs continues
                        if Lab_langue := derniere_langue:
                            entree_courante[Lab_langue] += " " + elem

            # Ne pas oublier d'ajouter la toute dernière entrée à la fin de la lecture du fichier
        if entree_courante is not None:
            data.append(entree_courante)

        
        return data



    # ------------------------------------------------------------------
    # Méthode 2 : format large
    # ------------------------------------------------------------------

    def to_wide(self) -> pd.DataFrame:
        """
        Transforme les données extraites en format large :
        une ligne par terme français, une colonne par dialecte.

        Les cellules vides (dialecte non traduit) sont représentées
        par une chaîne vide ou NaN.

        Ordre des colonnes : ["french_term", "Beb", "Bd", ..., "NgT"]

        Sauvegarde : output_dir/sara_wide.csv (encodage utf-8-sig)

        Returns:
            DataFrame au format large.
        """
        # Créer le DataFrame à partir des données brutes
        df = pd.DataFrame(self.raw_rows)
        
        # Réordonner les colonnes : d'abord french_term, puis les dialectes dans l'ordre
        cols = ["french_term"] + [code for code in SARA_LANGS.keys() if code in df.columns]
        df = df[[col for col in cols if col in df.columns]]
        
        # Sauvegarder en CSV
        output_file = self.output_dir / "sara_wide.csv"
        df.to_csv(output_file, index=False, encoding="utf-8-sig")
        print(f"Sauvegardé : {output_file}")
        
        return df

    # ------------------------------------------------------------------
    # Méthode 3 : format long
    # ------------------------------------------------------------------

    def to_long(self) -> pd.DataFrame:
        """
        Transforme les données en format long :
        une ligne par paire (terme_français, dialecte, mot_sara).

        Colonnes : source_lang, source_word, target_lang, target_word

        - source_lang  : toujours "French"
        - source_word  : le terme français
        - target_lang  : le nom complet du dialecte (ex. "Mbay")
        - target_word  : le mot dans ce dialecte

        N'incluez que les paires où le mot Sara n'est pas vide.

        Sauvegarde : output_dir/sara_long.csv (encodage utf-8-sig)

        Returns:
            DataFrame au format long.
        """
        rows = []
        
        for entry in self.raw_rows:
            french_term = entry.get("french_term", "")
            
            # Pour chaque dialecte
            for dialect_code, dialect_name in SARA_LANGS.items():
                if dialect_code in entry:
                    target_word = entry[dialect_code]
                    # N'inclure que si le mot Sara n'est pas vide
                    if target_word and str(target_word).strip():
                        rows.append({
                            "source_lang": "French",
                            "source_word": french_term,
                            "target_lang": dialect_name,
                            "target_word": target_word
                        })
        
        df_long = pd.DataFrame(rows)
        
        # Sauvegarder en CSV
        output_file = self.output_dir / "sara_long.csv"
        df_long.to_csv(output_file, index=False, encoding="utf-8-sig")
        print(f"Sauvegardé : {output_file}")
        
        return df_long

    # ------------------------------------------------------------------
    # Méthode 4 : fichiers par dialecte
    # ------------------------------------------------------------------

    def to_dialect_pairs(self) -> dict[str, pd.DataFrame]:
        """
        Produit un fichier CSV à deux colonnes pour chaque dialecte.

        Pour le dialecte "Mbay" (code "Mb"), le fichier aura :
        - Nom : pairs/mbay_french.csv
        - Colonnes : mbay | français

        Seules les lignes où le mot Sara n'est pas vide sont conservées.

        Sauvegarde : output_dir/pairs/{nom_dialecte_lower}_french.csv

        Returns:
            Dictionnaire {nom_dialecte: DataFrame}
        """
        # Créer le dossier pairs s'il n'existe pas
        pairs_dir = self.output_dir / "pairs"
        pairs_dir.mkdir(parents=True, exist_ok=True)
        
        dialect_dfs = {}
        
        for dialect_code, dialect_name in SARA_LANGS.items():
            rows = []
            
            for entry in self.raw_rows:
                if dialect_code in entry:
                    sara_word = entry[dialect_code]
                    french_word = entry.get("french_term", "")
                    
                    # N'inclure que si le mot Sara n'est pas vide
                    if sara_word and str(sara_word).strip():
                        rows.append({
                            dialect_name.lower(): sara_word,
                            "français": french_word
                        })
            
            if rows:
                df = pd.DataFrame(rows)
                dialect_dfs[dialect_name] = df
                
                # Sauvegarder en CSV
                filename = f"{dialect_name.lower()}_french.csv"
                output_file = pairs_dir / filename
                df.to_csv(output_file, index=False, encoding="utf-8-sig")
                print(f"Sauvegardé : {output_file}")
        
        return dialect_dfs

    # ------------------------------------------------------------------
    # Méthode principale
    # ------------------------------------------------------------------

    def run(self):
        """
        Exécute le pipeline complet :
        1. Extraction depuis le PDF
        2. Sauvegarde format large
        3. Sauvegarde format long
        4. Sauvegarde fichiers par dialecte
        """
        print("Extraction en cours...")
        self.raw_rows = self.extract()
        print(f"  {len(self.raw_rows)} entrées extraites")

        df_wide = self.to_wide()
        print(f"  Format large : {df_wide.shape[0]} termes × {df_wide.shape[1]} colonnes")

        df_long = self.to_long()
        print(f"  Format long  : {len(df_long)} paires de traduction")

        dialect_dfs = self.to_dialect_pairs()
        print(f"  {len(dialect_dfs)} fichiers par dialecte générés")

        print("Terminé.")


# ------------------------------------------------------------------
# Point d'entrée
# ------------------------------------------------------------------

if __name__ == "__main__":
    extractor = SaraExtractor(
        pdf_path="SaraLanguagesLexicon.pdf",
        output_dir="data/",
    )
    extractor.run()