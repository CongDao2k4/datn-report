# ===================== [MỚI] Baseline NDWI + tốc độ suy luận — dán vào 1 cell SAU cell test giai đoạn 2 =====================
# Dùng lại test_sets/test_names, counts_to_metrics, vùng lõi (core_mask) → cùng điều kiện đánh giá với 3 mô hình.

def otsu(vals, bins=256):
    h, e = np.histogram(vals, bins=bins, range=(-1, 1)); c = (e[:-1] + e[1:])/2
    w0 = np.cumsum(h); w1 = w0[-1] - w0; m = np.cumsum(h*c)
    mu0, mu1 = m/np.maximum(w0, 1), (m[-1] - m)/np.maximum(w1, 1)
    return float(c[np.argmax(w0*w1*(mu0 - mu1)**2)])

METHODS = ('NDWI > 0', 'NDWI + Otsu')
base_rows = []
for name, ds in zip(test_names, test_sets):
    g = {k: np.zeros(3) for k in METHODS}
    ev = {k: defaultdict(lambda: np.zeros(3)) for k in METHODS}
    for i, r in enumerate(tqdm(ds.rows, desc=f'NDWI {name}', leave=False)):
        x, lab = ds.read(i); x = np.nan_to_num(x)
        t, v = lab == 1, lab != gfd.IGN
        if ds.eval_core and ds.margin:
            v &= ds.core_mask(r)
        if not v.any():
            continue
        ndwi = (x[1] - x[3])/(x[1] + x[3] + 1e-6)          # (Green - NIR)/(Green + NIR), thứ tự band B,G,R,NIR
        for k, thr in zip(METHODS, (0.0, otsu(ndwi[v]))):
            p = ndwi > thr
            c = np.array([(p & t & v).sum(), (p & ~t & v).sum(), (~p & t & v).sum()], np.float64)
            g[k] += c; ev[k][r['_event']] += c
    for k in METHODS:
        per_ev = [counts_to_metrics(*c) for c in ev[k].values()]
        base_rows.append({'source': name, 'method': k, 'events': len(per_ev),
                          'event_iou': float(np.nanmean([m['iou'] for m in per_ev])),
                          **{f'global_{m}': val for m, val in counts_to_metrics(*g[k]).items()}})

res = ms_results[ms_results.threshold == MS_THRESHOLD].assign(method=f'ResNet34-UNet (τ={MS_THRESHOLD})')
baseline = pd.concat([pd.DataFrame(base_rows), res[['source', 'method', 'events', 'event_iou'] +
                      [c for c in res.columns if c.startswith('global_')]]], ignore_index=True)
baseline.to_csv(MS_RUN_DIR/'baseline_ndwi.csv', index=False)
display(baseline.round(4))
display(baseline.pivot_table(index='method', values=['global_iou', 'global_f1'], aggfunc='mean').round(4)
        .rename(columns={'global_iou': 'IoU TB đều 3 nguồn', 'global_f1': 'F1 TB đều 3 nguồn'}))

# ---- Tốc độ suy luận (chạy trên runtime T4). NB04/05: thay model_for_multisource bằng biến mô hình của notebook đó.
net = model_for_multisource.eval(); xb = torch.randn(8, 4, 512, 512, device=device)
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
    for _ in range(3): net(xb)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    for _ in range(10): net(xb)
    torch.cuda.synchronize()
ms = (time.time() - t0)/80*1000
n_tiles = math.ceil((10000 - 512)/256 + 1)**2                 # cảnh 10 000×10 000 px, stride 256
print(f'{torch.cuda.get_device_name()} | {ms:.1f} ms/tile 512² | {1000/ms:.1f} tile/s | '
      f'VRAM đỉnh {torch.cuda.max_memory_allocated()/2**30:.2f} GiB (batch 8) | '
      f'cảnh 10k×10k ≈ {n_tiles} tile ≈ {n_tiles*ms/1000:.0f} s')
