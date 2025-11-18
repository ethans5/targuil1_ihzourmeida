import os, json, numpy as np
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from utils import iter_files, extract_date_from_filename, ensure_dir
import pathlib

def xml_to_text(path):
    """Extrait le texte brut d'un fichier XML."""
    with open(path, "rb") as f:
        soup = BeautifulSoup(f, "lxml-xml")
    return soup.get_text(" ", strip=True)

def main():
    # === chemins automatiques ===
    base_dir = pathlib.Path(__file__).resolve().parents[1]
    raw_dir  = base_dir / "src" / "data" / "raw"
    out_dir  = base_dir / "src" / "outputs" / "matrices"
    ensure_dir(out_dir)

    print("RAW  ->", raw_dir)
    print("OUT  ->", out_dir)

    # === modèles utilisés ===
    simcse_model_name = "princeton-nlp/unsup-simcse-bert-base-uncased"
    sbert_model_name  = "sentence-transformers/all-MiniLM-L6-v2"

    print(f"Loading models...\n  SimCSE: {simcse_model_name}\n  SBERT : {sbert_model_name}")

    # === chargement des textes ===
    paths = sorted(list(iter_files(str(raw_dir), ext=(".xml",))))
    if not paths:
        print("❌ Aucun fichier XML trouvé dans", raw_dir)
        return

    texts = [xml_to_text(p) for p in paths]
    meta = [{"path": p, "file": os.path.basename(p), "group": extract_date_from_filename(os.path.basename(p))} for p in paths]
    print(f"Found {len(texts)} documents to embed.")

    # === SimCSE ===
    simcse = SentenceTransformer(simcse_model_name)
    sim_emb = simcse.encode(texts, batch_size=16, show_progress_bar=True, convert_to_numpy=True)
    np.savez_compressed(out_dir / "SimCSE-Origin.npz", mat=sim_emb.astype("float32"))
    with open(out_dir / "SimCSE-Origin.meta.json", "w", encoding="utf-8") as f:
        json.dump({"model": simcse_model_name, "meta": meta, "type": "SimCSE", "mode": "Origin"}, f, ensure_ascii=False, indent=2)
    print(f"[OK] SimCSE embeddings saved → {out_dir/'SimCSE-Origin.npz'}")

    # === SBERT ===
    sbert = SentenceTransformer(sbert_model_name)
    sb_emb = sbert.encode(texts, batch_size=16, show_progress_bar=True, convert_to_numpy=True)
    np.savez_compressed(out_dir / "SBERT-Origin.npz", mat=sb_emb.astype("float32"))
    with open(out_dir / "SBERT-Origin.meta.json", "w", encoding="utf-8") as f:
        json.dump({"model": sbert_model_name, "meta": meta, "type": "SBERT", "mode": "Origin"}, f, ensure_ascii=False, indent=2)
    print(f"[OK] SBERT embeddings saved → {out_dir/'SBERT-Origin.npz'}")

    print("✅ Embeddings generation complete!")

if __name__ == "__main__":
    main()
