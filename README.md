# Tiny Auto-EQ PoC (Pre-Training Setup)

Bu repo, `eğitimi başlatma` adımı hariç tüm hazırlığı tamamlamak için düzenlendi.

## Hedef
- Telefon/ucuz mikrofon konuşma kaydından `8-10 bant EQ gain` tahmini.
- Etiket üretimi: `VAD + utterance-level LTAS + 1/3 oktav smoothing`.
- Eğitim: tiny `CNN+MLP` (CoreML export uyumlu).

## 0) Ortam
```bash
chmod +x scripts/setup_env.sh
./scripts/setup_env.sh
```

MPS için önerilen env:
```bash
source scripts/mps_env.sh
```

## 1) Datasetleri indir
```bash
source .venv/bin/activate
python scripts/link_local_datasets.py
python scripts/download_datasets.py --all
```

Not:
- `link_local_datasets.py` önce bu makinede mevcut dataset klasörlerini bulup proje altına symlinkler.
- Bu komut VCTK + MUSAN + RIRS_NOISES indirir.
- DAPS/DR-VCTK isteğe bağlıdır ve `data/raw/manual` altına elle konur.

## 2) Temiz manifest üret
```bash
python scripts/build_manifest_from_vctk.py \
  --target-train-hours 8 \
  --target-val-hours 1 \
  --target-test-hours 1
```

## 3) Sentetik paired veri üret
```bash
python scripts/generate_synthetic_pairs.py
```

## 4) Otomatik etiket + feature üret
```bash
python src/prepare_labels.py --paired-manifest data/paired_manifest.csv
```

## 5) Hazırlık kontrolü
```bash
python scripts/check_data_ready.py
```

Bu aşamada yalnızca `train` komutu kalmış olur.

Alternatif tek komut (eğitim hariç her şey):
```bash
chmod +x scripts/prepare_all_except_train.sh
./scripts/prepare_all_except_train.sh
```
Not: Bu script otomatik indirme yapmaz. Eksik dataset varsa hata verip yol ister.
Not: Varsayılan olarak `LOW_STORAGE_MODE=1` ile geçici dosyaları temizler (`data/processed/degraded`, `data/raw/archives`).

Aggressive temizlik (ham datasetleri de siler):
```bash
AGGRESSIVE_RAW_CLEANUP=1 ./scripts/prepare_all_except_train.sh
```

Eksikse ve bilinçli olarak indirmek istersen:
```bash
python scripts/download_datasets.py --all
```

Tam otomatik bootstrap (indir + eğitim hariç tüm hazırlık):
```bash
chmod +x scripts/bootstrap_all_except_train.sh
./scripts/bootstrap_all_except_train.sh
```

## 6) Eğitim dışı yardımcı komutlar
- Inference (eğitimden sonra):
```bash
python src/infer.py --checkpoint checkpoints/best.pt --input-wav your.wav
```

- CoreML export (eğitimden sonra):
```bash
python src/coreml_export.py --checkpoint checkpoints/best.pt
```

## 16 GB M2 için kısa not
- Başlangıç varsayılanı: `batch_size=16`, `grad_accum_steps=2`, `num_workers=1`.
- Bu ayarla efektif batch yaklaşık `32` olur (daha düşük anlık bellekle).
- Data pipeline diskten yüklendiği için RAM pikini azaltmak adına küçük batch + sabit feature boyutu kullan.
- OOM sonrası:
  - batch düşür (`16 -> 8`)
  - gerekiyorsa `grad_accum_steps` artır (`2 -> 4`)
  - `torch.mps.empty_cache()` zaten epoch sonunda çağrılıyor
  - watermark oranlarını daha muhafazakar yap (`1.05/0.85` gibi)
