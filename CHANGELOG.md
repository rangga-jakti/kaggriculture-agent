# Kaggriculture Agent v8 — crew size re-tuned against a real competitor, not `starter`

## Insight kunci: parameter yang menang lawan `starter` ≠ parameter yang menang beneran

Optimizer v7 kemarin nyari `TARGET_CREW` terbaik dengan fitness = win rate
lawan `starter`. Ketemu `TARGET_CREW=7`. Tapi `starter` itu bot lemah,
hampir statis — buat ngalahin dia, strategi **aman skala kecil** udah
cukup, jadi optimizer nggak pernah "melihat" keuntungan dari skala lebih
besar karena nggak pernah butuh.

Setelah v7 di ladder ternyata rating-nya nggak ngalahin v6, saya coba
metrik yang lebih jujur: **self-play lawan v7 yang sekarang** (bukan
`starter`). Hasilnya beda total:

| TARGET_CREW | vs incumbent (crew=7) |
|---|---|
| 7 (baseline lawan dirinya sendiri) | ~50/50 (noise) |
| 9 | 5W-3L |
| **11** | **6W-2L** |
| 13 | 6W-2L, tapi kalah 2-6 lawan crew=11 langsung |

`TARGET_CREW=11` konsisten menang lawan crew=7 (baseline lama) DAN lawan
crew=13 (kekecilan headroom-nya sekarang jadi kepotong resiko overhead).
Divalidasi juga masih **30W-0L lawan `starter`** (nggak regresi), cuma
avg bank sedikit lebih rendah di matchup mudah itu (wajar — lawan lemah
nggak butuh skala segede itu).

## Pelajaran buat next iteration

Setiap kali optimasi parameter, **fitness function harus representasi
lawan yang beneran mau dikalahin**, bukan baseline yang paling gampang
diakses. `starter` cocok buat sanity-check ("nggak jelek-jelek amat"),
tapi buat nemuin batas atas performa, harus diuji lawan sesuatu yang
punya insentif serupa buat menang (di sini: v7 sendiri, sebagai proxy
paling deket yang kita punya buat "lawan kompetitif").

## Status

- v8 belum disubmit ke ladder — nunggu instruksi kamu
- Semua validasi di atas dari simulator ASLI (`kaggle_environments`),
  bukan mock

## Riwayat versi lengkap

- **v1**: mock simulator (tebakan, salah total)
- **v2**: dibangun ulang terhadap simulator asli, fix 4 bug fatal
- **v3**: fertilizer loop + unifikasi prioritas tugas
- **v4**: opponent-aware crop selection
- **v5**: safety net anti-crash
- **v6**: opponent-aware selling
- **v7**: rewrite berbasis data ladder asli (wheat-focus, hire agresif) — TARGET_CREW dioptimasi lawan `starter` (kurang representatif)
- **v8**: TARGET_CREW dituning ulang lawan v7 sendiri (proxy lawan kompetitif) — 7→11

## Cara pakai

```bash
pip install -U kaggle-environments pandas

python -c "
from kaggle_environments import make
env = make('kaggriculture', debug=True)
env.run(['main.py', 'starter'])
print(env.steps[-1][0].reward, env.steps[-1][1].reward)
"

kaggle competitions submit kaggriculture -f main.py -m "v8 crew=11 tuned vs real competitor"
```






