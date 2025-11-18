import os
import pathlib
from bs4 import BeautifulSoup
from utils import ensure_dir, tokenize_with_punct_separated
import spacy

def extract_text_from_xml(xml_path: str) -> str:
    """Lit un fichier XML et renvoie le texte brut."""
    with open(xml_path, "rb") as f:
        soup = BeautifulSoup(f, "lxml-xml")
    return soup.get_text(" ", strip=True)

def write_tokens(tokens, out_path):
    """Écrit les tokens dans un fichier texte."""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(" ".join(tokens))

def main():
    # === Répertoires automatiques dans src/data ===
    base_dir = pathlib.Path(__file__).resolve().parents[1]  # dossier Exercice1
    data_dir = base_dir / "src" / "data"
    raw_dir = data_dir / "raw"
    clean_dir = data_dir / "clean"
    lemm_dir = data_dir / "lemm"

    print("RAW  ->", raw_dir)
    print("CLEAN->", clean_dir)
    print("LEMM ->", lemm_dir)

    ensure_dir(clean_dir)
    ensure_dir(lemm_dir)

    # Charger spaCy (sans parser ni ner pour plus de vitesse)
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "textcat"])

    count = 0
    for dirpath, _, files in os.walk(raw_dir):
        for fn in files:
            if not fn.lower().endswith(".xml"):
                continue
            count += 1
            in_path = os.path.join(dirpath, fn)
            base = fn.rsplit(".", 1)[0]
            out_clean = clean_dir / f"{base}.txt"
            out_lemm = lemm_dir / f"{base}.txt"

            # --- Extraction du texte ---
            text = extract_text_from_xml(in_path)

            # --- Version Word : ponctuation séparée ---
            tokens = tokenize_with_punct_separated(text)
            write_tokens(tokens, out_clean)

            # --- Version Lemmatized ---
            doc = nlp(text)
            lemmas = []
            for tok in doc:
                if tok.is_punct:
                    lemmas.append(tok.text)
                elif tok.like_num:
                    continue
                else:
                    lemmas.append(tok.lemma_.lower())
            write_tokens(lemmas, out_lemm)

            print("processed:", fn)

    print("Total processed:", count)

if __name__ == "__main__":
    main()
