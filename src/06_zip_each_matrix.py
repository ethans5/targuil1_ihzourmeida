import os, zipfile, pathlib

def zip_file(src_path, dst_zip):
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(src_path, arcname=src_path.name)

def main():
    # chemins auto : mats = src/outputs/matrices, out = src/outputs/matrices/zips
    base_dir = pathlib.Path(__file__).resolve().parents[1]
    mats_dir = base_dir / "src" / "outputs" / "matrices"
    out_dir  = mats_dir / "zips"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("MATRICES ->", mats_dir)
    print("OUT      ->", out_dir)

    count = 0
    for npz in mats_dir.glob("*.npz"):
        dst = out_dir / (npz.stem + ".zip")
        zip_file(npz, dst)
        print("zipped:", dst.name)
        count += 1

    if count == 0:
        print("⚠️ Aucune matrice .npz trouvée à zipper.")
    else:
        print(f"✅ {count} fichiers zippés dans {out_dir}")

if __name__ == "__main__":
    main()
