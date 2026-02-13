# TODO (Training Hariç Hazırlık)

## Kod ve Plan
- [x] PoC planını revize et (VAD + LTAS + smoothing + 8-10 bant)
- [x] Proje iskeletini oluştur
- [x] Tiny model + hazırlık scriptleri ekle

## Ortam
- [x] `./scripts/setup_env.sh` çalıştır
- [ ] `source scripts/mps_env.sh`

## Veri
- [ ] `python scripts/link_local_datasets.py`
- [ ] Eksikse bilinçli indirme: `python scripts/download_datasets.py --all`
- [ ] `python scripts/build_manifest_from_vctk.py --target-train-hours 8 --target-val-hours 1 --target-test-hours 1`
- [ ] `python scripts/generate_synthetic_pairs.py`

Kısa yol:
- [ ] `chmod +x scripts/prepare_all_except_train.sh && ./scripts/prepare_all_except_train.sh`
- [ ] Tam otomatik: `chmod +x scripts/bootstrap_all_except_train.sh && ./scripts/bootstrap_all_except_train.sh`
- [ ] Low-storage temizlik (gerekirse manuel): `./scripts/cleanup_temp_data.sh`
- [ ] Aggressive temizlik (opsiyonel): `./scripts/cleanup_temp_data.sh --aggressive-raw`

## Etiket ve Feature
- [ ] `python src/prepare_labels.py --paired-manifest data/paired_manifest.csv`
- [ ] `python scripts/check_data_ready.py`

## Eğitim
- [ ] `python src/train.py --train-jsonl data/labels/train.jsonl --val-jsonl data/labels/val.jsonl`

Sadece bu son adımı özellikle beklemede bırakmak için eğitim komutu otomatik başlatılmıyor.
