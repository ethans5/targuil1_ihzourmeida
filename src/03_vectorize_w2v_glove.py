import os, json, numpy as np
from gensim.models import Word2Vec
from gensim.downloader import load as gload
from utils import iter_files, extract_date_from_filename, ensure_dir
from nltk.corpus import stopwords
STOP_WORDS = set(stopwords.words('english'))
import pathlib

def read_token_docs(folder):
    paths = sorted(list(iter_files(folder, ext=(".txt",))))
    docs, meta = [], []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            toks = f.read().split()
        docs.append([t for t in toks if t.isalpha() and t.lower() not in STOP_WORDS])  # garde uniquement les mots
        meta.append({
            "path": p,
            "file": os.path.basename(p),
            "group": extract_date_from_filename(os.path.basename(p))
        })
    return docs, meta

def doc_mean_vector(doc, kv, dim):
    vecs = [kv[w] for w in doc if w in kv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(dim, dtype=np.float32)

def main():
    # === chemins automatiques ===
    base_dir = pathlib.Path(__file__).resolve().parents[1]
    clean_dir = base_dir / "src" / "data" / "clean"
    lemm_dir  = base_dir / "src" / "data" / "lemm"
    out_dir   = base_dir / "src" / "outputs" / "matrices"
    ensure_dir(out_dir)

    method = "w2v"   # ou "glove" si tu veux changer
    size = 200
    window = 5
    min_count = 5

    print("CLEAN ->", clean_dir)
    print("LEMM  ->", lemm_dir)
    print("OUT   ->", out_dir)
    print("Method:", method, "| Dim:", size)

    for mode, folder in [("Word", clean_dir), ("Lemm", lemm_dir)]:
        docs, meta = read_token_docs(folder)

        if method == "w2v":
            model = Word2Vec(sentences=docs, vector_size=size,
                             window=window, min_count=min_count, workers=4)
            kv = model.wv
            dim = kv.vector_size
        else:
            model_name = f"glove-wiki-gigaword-{size}"
            kv = gload(model_name)
            dim = kv.vector_size

        mat = np.vstack([doc_mean_vector(doc, kv, dim) for doc in docs])
        base = out_dir / f"{method.upper()}-{mode}"
        np.savez_compressed(str(base) + ".npz", mat=mat.astype(np.float32))
        with open(str(base) + ".meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "dim": int(dim),
                "meta": meta,
                "type": method.upper(),
                "mode": mode
            }, f, ensure_ascii=False, indent=2)

        print(f"[OK] {method.upper()}-{mode}: docs={len(docs)} dim={dim}")

if __name__ == "__main__":
    main()
