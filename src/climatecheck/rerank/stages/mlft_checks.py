# Nền của notebook 09 và 10 là "mlft". Trọng số MiniLM tinh chỉnh phải có trong cache; thiếu thì sẽ học lại cả 5 fold, nên báo ngay ở đầu phiên.
MLFT_FOLDS = {p.stem.rsplit("fold", 1)[1] for root in (CACHE_DIR, *map(Path, CACHE_IMPORT)) for p in root.glob("finetune/mlft-*-fold*.pt")}
if len(MLFT_FOLDS) < N_FOLDS and not ALLOW_COLD_START:
    raise FileNotFoundError(f"Cache chỉ có {len(MLFT_FOLDS)}/{N_FOLDS} fold trọng số mlft. Gắn output notebook 08 của phiên A hoặc phiên D (v5.9.0 trở đi, có chạy mlft).")
print(f"Nền mlft: đủ {len(MLFT_FOLDS)} fold trọng số trong cache")
