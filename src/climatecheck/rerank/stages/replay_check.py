# Sau stage pool: pool dựng lại phải trùng từng dòng, đúng thứ tự, với pool của lượt trước; nếu không, khóa cache lệch và CPU phải chấm lại từ đầu.
_rebuilt = [(g, i, POOL_SOURCE[k, i]) for g, k in enumerate(CLAIM_ORDER) for i in POOL[k]]
_stored = REPLAY[["gid", "idx", "pool_src"]].to_numpy("int64")
if not np.array_equal(np.asarray(_rebuilt, dtype="int64"), _stored):
    raise ValueError("Pool dựng lại khác pool của lượt trước.")
VALIDATION["retrieval_replay"] = {"source": str(REPLAY_FILE), "sha256": file_hash(REPLAY_FILE), "pairs": len(REPLAY),
                                  "note": "các chỉ số recall của nhánh và candidate_recall_curve ở K > POOL_K không dùng được"}
del REPLAY, _rebuilt, _stored
print("Pool dựng lại TRÙNG pool của lượt trước, đúng thứ tự")
