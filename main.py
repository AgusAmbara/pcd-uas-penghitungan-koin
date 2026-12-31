"""Sistem penghitungan objek koin otomatis berbasis segmentasi thresholding dan operasi morfologi."""

import csv
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "output"

PARAM = {
    "sisi_maks": 640,
    "blur_kernel": 5,
    "global_thresh": 185,
    "adaptive_block": 41,
    "adaptive_c": 6,
    "kernel_closing": (7, 7),
    "kernel_opening": (5, 5),
    "kernel_erode_dilate": (3, 3),
    "min_area_mentah": 15,
    "min_area_objek": 500,
}


def muat_dataset(csv_path):
    items = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_path = DATASET_DIR / row["filename"]
            img = cv2.imread(str(img_path))
            if img is None:
                raise FileNotFoundError(f"Citra tidak ditemukan: {img_path}")
            items.append({
                "filename": row["filename"],
                "jumlah_asli": int(row["jumlah_asli"]),
                "kondisi": row["kondisi"],
                "sumber": row["sumber"],
                "image": img,
            })
    return items


def preprocessing(img_bgr):
    h, w = img_bgr.shape[:2]
    skala = PARAM["sisi_maks"] / max(h, w)
    resized = cv2.resize(img_bgr, (int(w * skala), int(h * skala)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    k = PARAM["blur_kernel"]
    blur = cv2.GaussianBlur(gray, (k, k), 0)
    return resized, gray, blur


def segmentasi_threshold(gray_blur, metode="otsu"):
    # Objek koin cenderung lebih gelap dari latar terang sehingga memakai THRESH_BINARY_INV
    if metode == "global":
        _, mask = cv2.threshold(gray_blur, PARAM["global_thresh"], 255, cv2.THRESH_BINARY_INV)
    elif metode == "otsu":
        _, mask = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif metode == "adaptive":
        mask = cv2.adaptiveThreshold(
            gray_blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            PARAM["adaptive_block"],
            PARAM["adaptive_c"],
        )
    else:
        raise ValueError(f"Metode thresholding tidak dikenal: {metode}")
    return mask


def perbaikan_morfologi(mask_biner):
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, PARAM["kernel_closing"])
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, PARAM["kernel_opening"])
    k_ed = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, PARAM["kernel_erode_dilate"])

    # Closing menutup lubang internal koin, lalu Opening membuang bintik derau latar belakang
    tahap_close = cv2.morphologyEx(mask_biner, cv2.MORPH_CLOSE, k_close)
    tahap_open = cv2.morphologyEx(tahap_close, cv2.MORPH_OPEN, k_open)
    tahap_erode = cv2.erode(tahap_open, k_ed, iterations=1)
    hasil = cv2.dilate(tahap_erode, k_ed, iterations=1)

    return {
        "closing": tahap_close,
        "opening": tahap_open,
        "erosion": tahap_erode,
        "final": hasil,
    }


def deteksi_komponen(mask_biner, min_area):
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask_biner)
    objek_list = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area >= min_area:
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[idx, 0]), float(centroids[idx, 1])
            objek_list.append({"bbox": (x, y, w, h), "area": area, "centroid": (cx, cy)})
    return objek_list


def gambar_anotasi(img_bgr, objek_list, judul_overlay=None):
    kanvas = img_bgr.copy()
    for nomor, obj in enumerate(objek_list, start=1):
        x, y, w, h = obj["bbox"]
        cv2.rectangle(kanvas, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(
            kanvas,
            str(nomor),
            (x + 4, max(y + 18, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )
    if judul_overlay:
        cv2.putText(kanvas, judul_overlay, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    return kanvas


def hitung_satu_citra(img_bgr, metode="otsu", pakai_morfologi=True):
    t0 = time.perf_counter()
    resized, gray, blur = preprocessing(img_bgr)
    mask_awal = segmentasi_threshold(blur, metode=metode)

    if pakai_morfologi:
        tahap = perbaikan_morfologi(mask_awal)
        mask_pakai = tahap["final"]
        min_area = PARAM["min_area_objek"]
    else:
        tahap = {"closing": mask_awal, "opening": mask_awal, "erosion": mask_awal, "final": mask_awal}
        mask_pakai = mask_awal
        min_area = PARAM["min_area_mentah"]

    objek = deteksi_komponen(mask_pakai, min_area=min_area)
    durasi_ms = (time.perf_counter() - t0) * 1000.0
    anotasi = gambar_anotasi(resized, objek)

    return {
        "resized": resized,
        "gray": gray,
        "blur": blur,
        "mask_awal": mask_awal,
        "tahap_morfologi": tahap,
        "mask_akhir": mask_pakai,
        "objek": objek,
        "jumlah": len(objek),
        "anotasi": anotasi,
        "waktu_ms": durasi_ms,
    }


def ubah_kecerahan(img_bgr, delta):
    return np.clip(img_bgr.astype(np.int16) + delta, 0, 255).astype(np.uint8)


def tambah_noise_sp(img_bgr, prob=0.05, seed=42):
    rng = np.random.default_rng(seed)
    out = img_bgr.copy()
    h, w = out.shape[:2]
    total = int(prob * h * w)
    ys = rng.integers(0, h, total)
    xs = rng.integers(0, w, total)
    tengah = total // 2
    out[ys[:tengah], xs[:tengah]] = 255
    out[ys[tengah:], xs[tengah:]] = 0
    return out


def evaluasi_metode(dataset):
    rekapan = []
    for metode in ["global", "otsu", "adaptive"]:
        for pakai_morf in [False, True]:
            hasil_per_citra = [hitung_satu_citra(d["image"], metode=metode, pakai_morfologi=pakai_morf) for d in dataset]
            err_abs = [abs(h["jumlah"] - d["jumlah_asli"]) for d, h in zip(dataset, hasil_per_citra)]
            tepat = sum(1 for d, h in zip(dataset, hasil_per_citra) if h["jumlah"] == d["jumlah_asli"])
            total_asli = sum(d["jumlah_asli"] for d in dataset)
            total_pred = sum(h["jumlah"] for h in hasil_per_citra)
            akurasi_objek = max(0.0, 1.0 - sum(err_abs) / total_asli) * 100.0
            rekapan.append({
                "metode": metode,
                "morfologi": "Sesudah" if pakai_morf else "Sebelum",
                "tepat_citra": tepat,
                "total_citra": len(dataset),
                "total_asli": total_asli,
                "total_terdeteksi": total_pred,
                "mae": float(np.mean(err_abs)),
                "akurasi_persen": akurasi_objek,
                "mean_ms": float(np.mean([h["waktu_ms"] for h in hasil_per_citra])),
                "detail": hasil_per_citra,
            })
    return rekapan


def uji_variasi_kondisi(dataset):
    skenario = {
        "Normal": lambda im: im,
        "Redup (-40)": lambda im: ubah_kecerahan(im, -40),
        "Terang (+40)": lambda im: ubah_kecerahan(im, 40),
        "Salt & Pepper (5%)": lambda im: tambah_noise_sp(im, prob=0.05),
    }
    hasil_uji = []
    for nama, fn in skenario.items():
        citra_uji = [(d["jumlah_asli"], fn(d["image"])) for d in dataset]
        for pakai_morf in [False, True]:
            preds = [hitung_satu_citra(im, metode="otsu", pakai_morfologi=pakai_morf) for _, im in citra_uji]
            err_abs = [abs(p["jumlah"] - target) for (target, _), p in zip(citra_uji, preds)]
            tepat = sum(1 for (target, _), p in zip(citra_uji, preds) if p["jumlah"] == target)
            total_asli = sum(target for target, _ in citra_uji)
            akurasi = max(0.0, 1.0 - sum(err_abs) / total_asli) * 100.0
            hasil_uji.append({
                "skenario": nama,
                "morfologi": "Sesudah" if pakai_morf else "Sebelum",
                "tepat_citra": tepat,
                "total_citra": len(dataset),
                "mae": float(np.mean(err_abs)),
                "akurasi_persen": akurasi,
                "mean_ms": float(np.mean([p["waktu_ms"] for p in preds])),
            })
    return hasil_uji


def simpan_visualisasi_pipeline(dataset, hasil_otsu):
    n = len(dataset)
    fig, axes = plt.subplots(n, 4, figsize=(13, n * 2.1))
    kolom = ["1. Input (Grayscale)", "2. Otsu Sebelum Morfologi", "3. Mask Sesudah Morfologi", "4. Output Anotasi & Hitung"]

    for i, (d, res) in enumerate(zip(dataset, hasil_otsu)):
        panels = [
            (res["gray"], True),
            (res["mask_awal"], True),
            (res["mask_akhir"], True),
            (cv2.cvtColor(res["anotasi"], cv2.COLOR_BGR2RGB), False),
        ]
        for j, (im_show, is_gray) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(im_show, cmap="gray" if is_gray else None)
            if i == 0:
                ax.set_title(kolom[j], fontsize=9.5, fontweight="bold", pad=6)
            if j == 0:
                ax.set_ylabel(f"{d['filename']}\n(Asli: {d['jumlah_asli']})", fontsize=8, fontweight="bold")
            if j == 3:
                ax.set_xlabel(f"Terdeteksi: {res['jumlah']} | Target: {d['jumlah_asli']}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hasil_pipeline_semua_citra.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def simpan_perbandingan_threshold_dan_morfologi(sample_data):
    # Tampilkan perbandingan 3 thresholding pada koin_06_plastik.jpg (latar lebih gelap dari putih)
    res_g = hitung_satu_citra(sample_data["image"], metode="global", pakai_morfologi=True)
    res_o = hitung_satu_citra(sample_data["image"], metode="otsu", pakai_morfologi=True)
    res_a = hitung_satu_citra(sample_data["image"], metode="adaptive", pakai_morfologi=True)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.0))
    baris_atas = [
        ("Citra Asli", cv2.cvtColor(res_o["resized"], cv2.COLOR_BGR2RGB), False),
        ("Global (T=185) Raw", res_g["mask_awal"], True),
        ("Otsu Raw", res_o["mask_awal"], True),
        ("Adaptive Raw", res_a["mask_awal"], True),
    ]
    baris_bawah = [
        (f"Otsu + Morfologi ({res_o['jumlah']} objek)", cv2.cvtColor(res_o["anotasi"], cv2.COLOR_BGR2RGB), False),
        (f"Global + Morfologi ({res_g['jumlah']})", res_g["mask_akhir"], True),
        (f"Otsu + Morfologi ({res_o['jumlah']})", res_o["mask_akhir"], True),
        (f"Adaptive + Morfologi ({res_a['jumlah']})", res_a["mask_akhir"], True),
    ]
    for col, (ttl, im, is_g) in enumerate(baris_atas):
        axes[0, col].imshow(im, cmap="gray" if is_g else None)
        axes[0, col].set_title(ttl, fontsize=9, fontweight="bold")
        axes[0, col].axis("off")
    for col, (ttl, im, is_g) in enumerate(baris_bawah):
        axes[1, col].imshow(im, cmap="gray" if is_g else None)
        axes[1, col].set_title(ttl, fontsize=9, fontweight="bold")
        axes[1, col].axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "perbandingan_thresholding.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def simpan_tahap_morfologi(sample_data):
    res = hitung_satu_citra(sample_data["image"], metode="otsu", pakai_morfologi=True)
    tahap = res["tahap_morfologi"]
    cnt_awal = len(deteksi_komponen(res["mask_awal"], PARAM["min_area_mentah"]))
    cnt_close = len(deteksi_komponen(tahap["closing"], PARAM["min_area_mentah"]))
    cnt_open = len(deteksi_komponen(tahap["opening"], PARAM["min_area_mentah"]))
    cnt_akhir = res["jumlah"]

    panel = [
        (f"Mask Awal Otsu ({cnt_awal} komp.)", res["mask_awal"]),
        (f"Setelah Closing ({cnt_close} komp.)", tahap["closing"]),
        (f"Setelah Opening ({cnt_open} komp.)", tahap["opening"]),
        (f"Erosion + Dilation ({cnt_akhir} objek)", tahap["final"]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, (ttl, im) in zip(axes, panel):
        ax.imshow(im, cmap="gray")
        ax.set_title(ttl, fontsize=9, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "tahapan_operasi_morfologi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def simpan_grafik_evaluasi(rekapan, hasil_uji):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))

    metode_list = ["global", "otsu", "adaptive"]
    label_m = ["Global (T=185)", "Otsu", "Adaptive"]
    x = np.arange(len(metode_list))
    lebar = 0.34

    acc_seb = [next(r["akurasi_persen"] for r in rekapan if r["metode"] == m and r["morfologi"] == "Sebelum") for m in metode_list]
    acc_ses = [next(r["akurasi_persen"] for r in rekapan if r["metode"] == m and r["morfologi"] == "Sesudah") for m in metode_list]

    b1 = axes[0].bar(x - lebar / 2, acc_seb, width=lebar, label="Sebelum Morfologi", color="#95a5a6")
    b2 = axes[0].bar(x + lebar / 2, acc_ses, width=lebar, label="Sesudah Morfologi", color="#2980b9")
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8.5)
    axes[0].set_title("Akurasi Hitung Sebelum vs Sesudah Morfologi", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(label_m, fontsize=9)
    axes[0].set_ylabel("Akurasi Penghitungan (%)")
    axes[0].set_ylim(0, 115)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper right", fontsize=8.5)

    sken_list = ["Normal", "Redup (-40)", "Terang (+40)", "Salt & Pepper (5%)"]
    x2 = np.arange(len(sken_list))
    mae_seb = [next(u["mae"] for u in hasil_uji if u["skenario"] == s and u["morfologi"] == "Sebelum") for s in sken_list]
    mae_ses = [next(u["mae"] for u in hasil_uji if u["skenario"] == s and u["morfologi"] == "Sesudah") for s in sken_list]

    b3 = axes[1].bar(x2 - lebar / 2, mae_seb, width=lebar, label="Sebelum Morfologi", color="#e67e22")
    b4 = axes[1].bar(x2 + lebar / 2, mae_ses, width=lebar, label="Sesudah Morfologi", color="#27ae60")
    for b in list(b3) + list(b4):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{b.get_height():.1f}", ha="center", fontsize=8.5)
    axes[1].set_title("Mean Absolute Error (MAE) Penghitungan (Otsu)", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Normal", "Redup", "Terang", "S&P 5%"], fontsize=9)
    axes[1].set_ylabel("MAE Jumlah Objek (Lebih Kecil Lebih Baik)")
    axes[1].set_ylim(0, max(mae_seb) * 1.15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "evaluasi_akurasi_dan_mae.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def simpan_csv(dataset, rekapan, hasil_uji):
    otsu_seb = next(r["detail"] for r in rekapan if r["metode"] == "otsu" and r["morfologi"] == "Sebelum")
    otsu_ses = next(r["detail"] for r in rekapan if r["metode"] == "otsu" and r["morfologi"] == "Sesudah")
    glob_ses = next(r["detail"] for r in rekapan if r["metode"] == "global" and r["morfologi"] == "Sesudah")
    adap_ses = next(r["detail"] for r in rekapan if r["metode"] == "adaptive" and r["morfologi"] == "Sesudah")

    with open(OUTPUT_DIR / "hasil_penghitungan.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "filename", "jumlah_asli",
            "otsu_sebelum", "otsu_sesudah",
            "global_sesudah", "adaptive_sesudah",
            "selisih_otsu", "waktu_ms",
        ])
        for d, o0, o1, g1, a1 in zip(dataset, otsu_seb, otsu_ses, glob_ses, adap_ses):
            w.writerow([
                d["filename"], d["jumlah_asli"],
                o0["jumlah"], o1["jumlah"], g1["jumlah"], a1["jumlah"],
                o1["jumlah"] - d["jumlah_asli"], f"{o1['waktu_ms']:.2f}",
            ])

    with open(OUTPUT_DIR / "perbandingan_metode.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metode", "morfologi", "tepat_citra", "total_citra", "total_asli", "total_terdeteksi", "mae", "akurasi_persen", "rata_ms"])
        for r in rekapan:
            w.writerow([
                r["metode"], r["morfologi"], r["tepat_citra"], r["total_citra"],
                r["total_asli"], r["total_terdeteksi"],
                f"{r['mae']:.2f}", f"{r['akurasi_persen']:.2f}", f"{r['mean_ms']:.2f}",
            ])

    with open(OUTPUT_DIR / "evaluasi_kondisi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["skenario", "morfologi", "tepat_citra", "total_citra", "mae", "akurasi_persen", "rata_ms"])
        for u in hasil_uji:
            w.writerow([
                u["skenario"], u["morfologi"], u["tepat_citra"], u["total_citra"],
                f"{u['mae']:.2f}", f"{u['akurasi_persen']:.2f}", f"{u['mean_ms']:.2f}",
            ])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = muat_dataset(DATASET_DIR / "labels.csv")

    _ = hitung_satu_citra(dataset[0]["image"], metode="otsu", pakai_morfologi=True)

    rekapan = evaluasi_metode(dataset)
    hasil_uji = uji_variasi_kondisi(dataset)

    otsu_seb = next(r["detail"] for r in rekapan if r["metode"] == "otsu" and r["morfologi"] == "Sebelum")
    otsu_ses = next(r["detail"] for r in rekapan if r["metode"] == "otsu" and r["morfologi"] == "Sesudah")
    glob_ses = next(r["detail"] for r in rekapan if r["metode"] == "global" and r["morfologi"] == "Sesudah")
    adap_ses = next(r["detail"] for r in rekapan if r["metode"] == "adaptive" and r["morfologi"] == "Sesudah")

    print(f"Dataset dimuat: {len(dataset)} citra")
    print(f"{'File':<22} {'Asli':>4} {'Otsu(Seb)':>10} {'Otsu(Ses)':>10} {'Glob(Ses)':>10} {'Adap(Ses)':>10} {'ms':>7}")
    for d, o0, o1, g1, a1 in zip(dataset, otsu_seb, otsu_ses, glob_ses, adap_ses):
        print(
            f"{d['filename']:<22} {d['jumlah_asli']:4d} "
            f"{o0['jumlah']:10d} {o1['jumlah']:10d} {g1['jumlah']:10d} {a1['jumlah']:10d} {o1['waktu_ms']:7.2f}"
        )

    print("\nRingkasan Perbandingan Thresholding (Sebelum vs Sesudah Morfologi):")
    print(f"{'Metode':<10} {'Morfologi':<10} {'Tepat':>7} {'MAE':>7} {'Akurasi':>9} {'ms':>7}")
    for r in rekapan:
        print(
            f"{r['metode']:<10} {r['morfologi']:<10} "
            f"{r['tepat_citra']:2d}/{r['total_citra']:<4d} {r['mae']:7.2f} {r['akurasi_persen']:8.2f}% {r['mean_ms']:7.2f}"
        )

    print("\nPengujian Variasi Pencahayaan dan Noise (Otsu):")
    print(f"{'Skenario':<20} {'Morfologi':<10} {'Tepat':>7} {'MAE':>7} {'Akurasi':>9} {'ms':>7}")
    for u in hasil_uji:
        print(
            f"{u['skenario']:<20} {u['morfologi']:<10} "
            f"{u['tepat_citra']:2d}/{u['total_citra']:<4d} {u['mae']:7.2f} {u['akurasi_persen']:8.2f}% {u['mean_ms']:7.2f}"
        )

    simpan_visualisasi_pipeline(dataset, otsu_ses)
    simpan_perbandingan_threshold_dan_morfologi(dataset[5])  # koin_06_plastik.jpg
    simpan_tahap_morfologi(dataset[1])  # koin_02_euro.jpg
    simpan_grafik_evaluasi(rekapan, hasil_uji)
    simpan_csv(dataset, rekapan, hasil_uji)
    print(f"\nSemua hasil disimpan ke: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
