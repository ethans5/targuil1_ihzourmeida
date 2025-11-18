import os, json, numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from utils import iter_files, extract_date_from_filename, ensure_dir

class BM25OkapiTransformer:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.idf_, self.avgdl_, self.df_, self.n_docs_ = None, None, None, None

    def fit(self, X_counts):
        X = X_counts.tocsr().astype(np.float64)
        n_docs, n_terms = X.shape
        df = np.diff(X.tocsc().indptr)
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        self.idf_, self.df_, self.n_docs_ = idf, df, n_docs
        dl = np.asarray(X.sum(axis=1)).ravel()
        self.avgdl_ = dl.mean() if n_docs else 0.0
        return self

    def transform(self, X_counts):
        X = X_counts.tocsr().astype(np.float64)
        dl = np.asarray(X.sum(axis=1)).ravel()
        X_coo = X.tocoo(copy=True)
        norm = self.k1 * (1 - self.b + self.b * (dl[X_coo.row] / (self.avgdl_ + 1e-12)))
        X_coo.data = (X_coo.data * (self.k1 + 1)) / (X_coo.data + norm + 1e-12)
        X_bm25 = X_coo.tocsr().multiply(self.idf_)
        return X_bm25

def read_docs(folder):
    paths = sorted(list(iter_files(folder, ext=(".txt",))))
    texts, meta = [], []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            texts.append(f.read())
        meta.append({
           
            "path": p,
            "file": os.path.basename(p),
            "group": extract_date_from_filename(os.path.basename(p))
        })
    return texts, meta

def save_sparse(path, X):
    ensure_dir(os.path.dirname(path))
    sparse.save_npz(path, X)

def main():
    import pathlib
    base_dir = pathlib.Path(__file__).resolve().parents[1]
    clean_dir = base_dir / "src" / "data" / "clean"
    lemm_dir  = base_dir / "src" / "data" / "lemm"
    out_dir   = base_dir / "src" / "outputs" / "matrices"
    ensure_dir(out_dir)

    print("CLEAN ->", clean_dir)
    print("LEMM  ->", lemm_dir)
    print("OUT   ->", out_dir)

    for mode, folder in [("Word", clean_dir), ("Lemm", lemm_dir)]:
        texts, meta = read_docs(folder)

        count_vec = CountVectorizer(min_df=5, max_df=0.95, stop_words="english")
        X_counts = count_vec.fit_transform(texts)
        vocab = count_vec.get_feature_names_out()

        tfidf = TfidfVectorizer(vocabulary=count_vec.vocabulary_, norm="l2", use_idf=True)
        X_tfidf = tfidf.fit_transform(texts)

        base = out_dir / f"TFIDF-{mode}"
        save_sparse(str(base) + ".npz", X_tfidf)
        with open(str(base) + ".meta.json", "w", encoding="utf-8") as f:
            json.dump({"vocab": list(vocab), "meta": meta, "type": "TFIDF", "mode": mode}, f, ensure_ascii=False, indent=2)

        bm25 = BM25OkapiTransformer().fit(X_counts)
        X_bm25 = bm25.transform(X_counts)
        base_bm25 = out_dir / f"BM25-{mode}"
        save_sparse(str(base_bm25) + ".npz", X_bm25)
        with open(str(base_bm25) + ".meta.json", "w", encoding="utf-8") as f:
            json.dump({"vocab": list(vocab), "meta": meta, "type": "BM25", "mode": mode}, f, ensure_ascii=False, indent=2)

        print(f"[OK] {mode}: vocab={len(vocab)} docs={len(texts)}")

if __name__ == "__main__":
    main()
