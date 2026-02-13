# Tiny Auto-EQ PoC Plan (Podcast/Studio Hissi)

## 1) Amaç ve Kapsam
- Amaç: Telefon/ucuz mikrofon konuşma kaydını, tonal olarak podcast/stüdyo hissine yaklaştırmak.
- PoC kapsamı: Sadece `Auto-EQ` modeli (tiny CNN+MLP, `8-10 sabit bant gain`) + opsiyonel kural tabanlı loudness sabitleme.
- Başarı kriteri: A/B dinlemede belirgin iyileşme + temel metriklerde iyileşme.

## 2) Araştırma Özeti (Kısa)
- Konuşma tarafında açık kaynak “tek başına speech/podcast auto-EQ SOTA ürün” net değil; en sağlam teknik çizgi, parametric EQ parametre tahmini + differentiable DSP.
- Tiny/on-device için en pratik yaklaşım: ses üreten büyük model yerine doğrudan EQ parametresi tahmin eden küçük model.
- CoreML için PyTorch -> CoreML dönüşümü resmi olarak destekli.

## 3) PoC için 4 Kritik Maddeyi Netleştirme

### 3.1 Eğitim Verisi (5-10 saat hedef)
- Çekirdek paired veri (en değerli):
  - `DAPS` (device vs produced eşleşmeli): https://zenodo.org/records/4660670
  - `DR-VCTK` küçük subset (device-recorded): https://datashare.ed.ac.uk/handle/10283/3038
  - `DR-VCTK` tam sürüm (opsiyonel): https://zenodo.org/records/6680539
- Ek temiz konuşma havuzu (paired açığını kapatmak için):
  - `VCTK 0.92`: https://datashare.ed.ac.uk/handle/10283/3443
  - `LibriTTS-R`: https://www.openslr.org/141/
- Podcast tonuna yakın ek veri (opsiyonel):
  - `NaturalVoices_VC_0.1`: https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_0.1

### 3.2 Test Verisi (eğitimden ayrı)
- Mutlaka ayrı speaker/senaryo.
- Öneri:
  - DAPS + DR-VCTK’den ayrı speaker split
  - Kendi gerçek telefon kayıtların (30-50 kısa klip)
  - Kalite referansı için NISQA corpus subset: https://zenodo.org/records/4728081

### 3.3 Etiket Üretimi (manuel değil, otomatik)
- Elde hazır “EQ gain etiketi” yok; otomatik üretilir.
- Mantık:
  1. `input` (kötü) ve `target` (iyi) dosyayı eşleştir.
  2. Aynı sample rate/loudness’e getir.
  3. VAD ile yalnızca `voiced` frame’leri seç.
  4. Her dosya için `utterance-level LTAS` (uzun dönem ortalama spektrum) çıkar.
  5. LTAS üzerine `1/3 oktav smoothing` uygula (reverb comb-filter etkisini azaltmak için).
  6. `target_ltas - input_ltas` fark eğrisi çıkar.
  7. Fark eğrisini `8-10 sabit bant` EQ gain’ine fit et (gain sınırı ±6 dB).
  8. Etiketi gain vektörü olarak kaydet.

### 3.4 Sabit Değerlendirme Seti
- “Freeze test set” oluştur (ör. 100 klip).
- Her deneyde aynı set:
  - A/B dinleme
  - Spektral hata (L1/L2)
  - Loudness kontrol (LUFS)
  - Opsiyonel non-intrusive kalite skoru (NISQA)

## 4) PoC Veri Bütçesi (Minimum)
- Eğitim: `5-10 saat`
- Validasyon: `~1 saat`
- Test: `~1 saat`
- Toplam: `7-12 saat`

Not: 3-5 saatle de başlanır ama sonuçlar daha oynak olur.

## 5) Mimari Seçim (Pratik ve CoreML Dostu)

### 5.1 Model
- Girdi: 256-bin log-spektrum (veya 256xT küçük pencere)
- Model: Tiny `CNN + MLP`
- Çıkış: `8-10 sabit bant gain` (PoC için önerilen)

### 5.2 Neden CNN+MLP?
- MLP-only daha basit ama frekans lokal paternlerini daha zayıf yakalar.
- CNN+MLP düşük maliyetle daha iyi genelleme sağlar.
- CoreML’e dönüştürmesi pratik.

## 6) Proje Dosya Yapısı (Tam Otomasyon)
```text
project/
  data/
    raw/
    paired_manifest.csv
    processed/
    labels/
  src/
    prepare_labels.py
    train.py
    infer.py
    coreml_export.py
    dsp/
      eq.py
      loudness.py
    models/
      tiny_cnn_mlp.py
  checkpoints/
  eval/
    test_manifest.csv
    ab_results.csv
  requirements.txt
  README.md
```

## 7) Script Detayları

### 7.1 `prepare_labels.py`
- Girdi: `paired_manifest.csv` (`input_wav,target_wav,split,speaker_id`)
- Adımlar:
  1. Resample (örn. 24k veya 48k, tek standarda çek).
  2. Loudness normalize (örn. -23 LUFS çalışma seviyesi).
  3. VAD ile voiced frame seç.
  4. Her dosya için `LTAS` çıkar (utterance-level, zaman hizalaması gerektirmez).
  5. LTAS'e 1/3 oktav smoothing uygula.
  6. `target_ltas - input_ltas` farkından `8-10 sabit bant gain` fit et (gain clamp: ±6 dB).
  7. Etiketi `labels/*.jsonl` olarak yaz.
- Çıktı örneği:
```json
{"id":"utt_0001","split":"train","x_feat":"...npy","eq_gain_db":[-1.1,-0.6,0.2,1.0,1.5,0.7,-0.2,-0.5,0.1,0.0]}
```

### 7.2 `train.py`
- Girdi: `labels/*.jsonl` + feature `.npy`
- Model: tiny CNN+MLP (yaklaşık 50K-300K parametre)
- Kayıp:
  - `L_param`: tahmin gain vs hedef gain
  - `L_spec_weighted`: tahmin EQ etkisi vs hedef fark eğrisi (frekans ağırlıklı)
  - `L_smooth`: bantlar arası aşırı zıplamayı cezalandır
- Örnek toplam loss:
  - `L = 1.0*L_param + 0.5*L_spec_weighted + 0.1*L_smooth`
- Eğitim çıktısı:
  - `checkpoints/best.pt`
  - `training_log.csv`

### 7.3 `infer.py`
- Girdi: tek `wav`
- Çıktı:
  - Önerilen EQ parametreleri (`json`)
  - Uygulanmış ses (`enhanced.wav`)
- İş akışı:
  1. Feature çıkar
  2. Modelden gain tahmini
  3. Biquad EQ uygula
  4. Opsiyonel limiter/loudness normalize uygula

### 7.4 `coreml_export.py`
- Amaç: `best.pt` -> `.mlpackage`
- Adımlar:
  1. TorchScript trace/script
  2. `coremltools.convert(...)`
  3. Gerekirse weight quantization (8-bit/4-bit)
- Çıktı:
  - `checkpoints/tiny_autoeq.mlpackage`

## 8) Ortam ve Sürüm Önerisi (M2 Air 16 GB)
- Python: `3.11`
- PyTorch + torchaudio: aynı ana sürüm (eşleşmeli)
- coremltools: `8+`
- Diğer: `numpy`, `scipy`, `librosa`, `soundfile`

MPS kontrol:
```bash
python - <<'PY'
import torch
print(torch.__version__)
print("mps:", torch.backends.mps.is_available())
PY
```

## 9) Değerlendirme Protokolü
- Subjektif:
  - Kör A/B (orijinal vs işlenmiş), 20-30 örnekle başla.
- Objektif:
  - Spektral hata (input->target farkına yakınlık)
  - LUFS hedefe yakınlık
  - NISQA skoru (opsiyonel)
- Geçme kriteri (PoC):
  - A/B testinde çoğunluk “işlenmiş”i tercih ediyor olmalı.

## 10) 7 Günlük Uygulama Planı
1. Gün: Veri indirme + manifest hazırlama + split.
2. Gün: `prepare_labels.py` (tam otomatik etiket üretimi).
3. Gün: Tiny model + `train.py` ilk eğitim.
4. Gün: `infer.py` + ilk A/B dinleme turu.
5. Gün: Loss/augment tuning.
6. Gün: CoreML export + cihazda hız testi.
7. Gün: Sonuç raporu + MVP kararı (devam / pivot).

## 11) Riskler ve Önlemler
- Risk: Model “aşırı EQ” yapabilir.
  - Önlem: gain clamp (±6 dB), smoothing loss.
- Risk: Veri domain farkı (podcast vs okuma verisi).
  - Önlem: podcast benzeri opsiyonel veri ekleme + küçük fine-tune.
- Risk: Test sızıntısı (aynı speaker).
  - Önlem: speaker-level split.
- Risk: Tüm seslerin aynı tona zorlanması.
  - Önlem: hedef eğriyi tek tip değil, hafif varyantlı preset ailesiyle tanımla.

## 12) Referanslar (Araştırma)
- DAPS: https://zenodo.org/records/4660670
- DR-VCTK (subset): https://datashare.ed.ac.uk/handle/10283/3038
- DR-VCTK (full): https://zenodo.org/records/6680539
- VCTK 0.92: https://datashare.ed.ac.uk/handle/10283/3443
- LibriTTS-R: https://www.openslr.org/141/
- NISQA Corpus: https://zenodo.org/records/4728081
- MUSAN: https://www.openslr.org/17/
- RIRS_NOISES: https://www.openslr.org/28/
- VoiceBank+DEMAND (Edinburgh): https://datashare.ed.ac.uk/handle/10283/2791/
- DAFx 2020 (Differentiable Biquads EQ matching): https://www.dafx.de/paper-archive/2020/proceedings/papers/DAFx2020_paper_7.pdf
- DAFx 2024 (CNN tabanlı Auto EQ): https://www.dafx.de/paper-archive/2024/papers/DAFx24_paper_27.pdf
- dasp-pytorch (auto EQ örnekleri): https://github.com/csteinmetz1/dasp-pytorch
- CoreML conversion: https://apple.github.io/coremltools/docs-guides/source/load-and-convert-model.html
- CoreML optimization overview: https://apple.github.io/coremltools/docs-guides/source/opt-overview.html
- Apple PyTorch on Mac (MPS): https://developer.apple.com/metal/pytorch/
- ITU P.808 toolkit (open-source): https://github.com/microsoft/P.808

---

## 13) Sonraki Adım
Bu doküman bazında direkt kodlamaya geçilebilir. İlk implementasyon hedefi:
- `prepare_labels.py` + `train.py` + `infer.py` + `coreml_export.py`
- İlk 5-10 saat veriyle çalışan uçtan uca PoC.
