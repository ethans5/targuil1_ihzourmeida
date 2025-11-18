import os, json, numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_selection import chi2, mutual_info_classif
from utils import ensure_dir
import pathlib

def load_sparse_npz(path):
    return sparse.load_npz(path)

def load_meta(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def topk_scores(scores, names, k=100):
    idx = np.argsort(-scores)[:k]
    return [(names[i], float(scores[i])) for i in idx]

def build_labels(meta):
    groups = [m.get("group", "unknown") for m in meta]
    uniq = {g: i for i, g in enumerate(sorted(set(groups)))}
    y = np.array([uniq[g] for g in groups], dtype=int)
    return y, uniq

def process_matrix(base, excel_writer, sheet_prefix, k=200):
    X = load_sparse_npz(str(base) + ".npz")
    info = load_meta(str(base) + ".meta.json")
    vocab, meta = info["vocab"], info["meta"]
    y, labelmap = build_labels(meta)

    # Chi2
    chi2_scores, _ = chi2(X, y)
    chi_df = pd.DataFrame(topk_scores(chi2_scores, vocab, k), columns=["feature", "score"])

    # Information Gain
    mi_scores = mutual_info_classif(X, y, discrete_features=True, random_state=0)
    mi_df = pd.DataFrame(topk_scores(mi_scores, vocab, k), columns=["feature", "score"])

    chi_df.to_excel(excel_writer, sheet_name=f"{sheet_prefix}-chi2", index=False)
    mi_df.to_excel(excel_writer, sheet_name=f"{sheet_prefix}-infogain", index=False)
    return {"labels": labelmap, "n_docs": X.shape[0], "n_features": X.shape[1]}

def main():
    # === chemins automatiques ===
    base_dir = pathlib.Path(__file__).resolve().parents[1]
    mats_dir = base_dir / "src" / "outputs" / "matrices"
    excel_dir = base_dir / "src" / "outputs" / "excel"
    ensure_dir(excel_dir)

    excel_path = excel_dir / "features.xlsx"
    print("MATRICES ->", mats_dir)
    print("EXCEL    ->", excel_path)

    pairs = [("TFIDF-Word", "TFIDF-Word"), ("TFIDF-Lemm", "TFIDF-Lemm")]
    with pd.ExcelWriter(excel_path, engine="openpyxl") as xw:
        summary = {}
        for base_name, sheet in pairs:
            base = mats_dir / base_name
            if not os.path.exists(str(base) + ".npz"):
                print("⚠️  Fichier manquant :", base)
                continue
            meta = process_matrix(base, xw, sheet, k=200)
            summary[sheet] = meta
        pd.DataFrame.from_dict(summary, orient="index").to_excel(xw, sheet_name="summary")

    print("✅ Excel exporté avec succès →", excel_path)

if __name__ == "__main__":
    main()
