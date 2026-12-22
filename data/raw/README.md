# Dữ liệu gốc

Tải dữ liệu từ các nguồn chính thức được liệt kê trong `docs/competition.md` và lưu tại đây. Giữ nguyên file gốc; không commit dữ liệu vào Git.

Gợi ý bố trí:

```text
raw/
  claims/          # dữ liệu claims Đức/Ả Rập từ Hugging Face
  publications/          # corpus abstracts tiếng Anh, bản datasets.save_to_disk (.arrow)
  publications_parquet/  # cùng corpus, file Parquet gốc byte-for-byte từ HF (xem source.json)
```

Corpus: `rabuahmad/climatecheck_publications_corpus`, revision `ace5f2a1c6418f56630d999b01e5e06bce828dba`, 394.269 abstract. Tải lại file gốc:

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('rabuahmad/climatecheck_publications_corpus', 'climatecheck_publications_corpus.parquet', repo_type='dataset', revision='ace5f2a1c6418f56630d999b01e5e06bce828dba', local_dir='data/raw/publications_parquet')"
```
