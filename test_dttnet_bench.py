import sys, torch, time
sys.path.insert(0, '/Users/sait/Downloads/ht/DTTNet-Pytorch')
sys.stdout.reconfigure(line_buffering=True)

from src.dp_tdf.dp_tdf_net import DPTDFNet

config = dict(
    target_name='vocals', lr=0.0001, optimizer='adamW',
    dim_f=2048, dim_t=256, n_fft=6144, hop_length=1024, overlap=3072, audio_ch=2,
    block_type='TFC_TDF_Res2', num_blocks=5, l=3, g=32, k=3, bn=8, bias=False,
    bn_norm='BN',
    bandsequence=dict(rnn_type='LSTM', bidirectional=True, num_layers=4, n_heads=2),
)

print("DTTNet vocals model oluşturuluyor...")
model = DPTDFNet(**config)
model.eval()

total = sum(p.numel() for p in model.parameters())
print(f"Params: {total/1e6:.2f}M")

# STFT input: (1, 4, 2048, 256) = stereo * real/imag * freq * time
x = torch.randn(1, 4, 2048, 256)
segment_sec = 1024 * 255 / 44100  # ~5.9s
N = 3

print(f"Segment: {segment_sec:.1f}s")

# CPU
print("\n1. PyTorch CPU...")
with torch.no_grad():
    _ = model(x)
    t0 = time.perf_counter()
    for _ in range(N):
        _ = model(x)
    ms = (time.perf_counter() - t0) / N * 1000
print(f"   {ms:.0f}ms | {segment_sec*1000/ms:.1f}x RT")

# MPS
print("\n2. PyTorch MPS...")
device = torch.device("mps")
m2 = model.to(device)
x2 = x.to(device)
with torch.no_grad():
    _ = m2(x2); torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        _ = m2(x2); torch.mps.synchronize()
    ms2 = (time.perf_counter() - t0) / N * 1000
print(f"   {ms2:.0f}ms | {segment_sec*1000/ms2:.1f}x RT")

print("\nDone!")
