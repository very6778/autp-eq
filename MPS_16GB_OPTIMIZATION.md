# Apple MPS Optimization Notes (M2 Air 16 GB)

Bu not, PoC eğitimini tek cihazda daha stabil yürütmek için hazırlanmıştır.

## 1) Resmi Olarak Desteklenen Temeller
- PyTorch MPS backend (Apple Metal):  
  https://developer.apple.com/metal/pytorch/
- MPS backend notları ve environment variable açıklamaları:  
  https://docs.pytorch.org/docs/stable/mps_environment_variables.html
- MPS memory API (`set_per_process_memory_fraction`, `empty_cache`):  
  https://docs.pytorch.org/docs/stable/generated/torch.mps.set_per_process_memory_fraction.html  
  https://docs.pytorch.org/docs/stable/mps.html

## 2) 16 GB Unified Memory İçin Pratik Ayar

Önerilen başlangıç env:
```bash
source scripts/mps_env.sh
```

Neden:
- `PYTORCH_ENABLE_MPS_FALLBACK=1`: MPS'te olmayan op varsa CPU fallback ile eğitim kopmaz.
- `HIGH/LOW_WATERMARK_RATIO`: allocator davranışını daha kontrollü tutar; 16 GB cihazda ani OOM riskini azaltır.

## 3) Eğitim Parametreleri (Bu Proje İçin)
- Başlangıç: `batch_size=16`, `grad_accum_steps=2`, `num_workers=1`
- OOM olursa:
  1. `batch_size 16 -> 8`
  2. `grad_accum_steps 2 -> 4`
  3. `num_workers 1 -> 0`
  4. watermark oranlarını düşür (`1.05 / 0.85`)

## 4) Model ve Pipeline Tarafı
- Tiny model (50K-300K parametre) seçimi 16 GB için doğru.
- Feature ve label ön-hazırlığını offline yapmak eğitim anındaki RAM kullanımını azaltır.
- Sabit giriş boyutu (`256 bin`) CoreML dönüşümü için de daha güvenlidir.

## 5) CoreML / Deploy
- PyTorch model dönüşümü:  
  https://apple.github.io/coremltools/docs-guides/source/load-and-convert-model.html
- CoreML optimizasyon ve quantization:
  https://apple.github.io/coremltools/docs-guides/source/opt-overview.html

Öneri:
- Önce FP32 modeli doğru çalıştır.
- Sonra CoreML tarafında quantization ile hız/boyut iyileştir.
