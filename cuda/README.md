# CUDA PoC Workspace

Bu klasor, mevcut MPS odakli akisi bozmadan Colab CUDA/T4 icin PoC egitimini ayirmak icin eklendi.

## Dosyalar

- `cuda/voicebank_poc_colab.ipynb`: Uctan uca Colab notebook
- `cuda/build_voicebank_manifest.py`: VoiceBank+DEMAND (HF) -> `paired_manifest.csv` + wav export

## Hedef Akis

1. VoiceBank+DEMAND verisini indir
2. `data/paired_manifest.csv` olustur
3. `src/prepare_labels.py` ile etiketleri cikar
4. 100-step dry run yap
5. 5000-step PoC egitimi baslat

Notebook varsayilanlari:

- Device: `cuda`
- Precision: `fp16` (AMP)
- PoC step: `5000`

Colab ilk hucre varsayilan repo:

- `https://github.com/very6778/autp-eq.git`
