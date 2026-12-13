# Training seluruh model

Gunakan environment `collage`. Empat model sesuai GDD:

| Model | CLI | Replay | n |
|---|---|---|---:|
| M1 | ddqn | uniform | 1 |
| M2 | ddqn-per | prioritized | 1 |
| M3 | ddqn-nstep | uniform | 3 |
| M4 | ddqn-per-nstep | prioritized | 3 |

## Jalankan 20.000 episode

```bash
conda activate collage
python -m experiments.train_all --episodes 5000 --seeds 42 --opponent mixed \
  --output checkpoints/all_models_5k
```

Artinya **5.000 episode untuk masing-masing model**, bukan 5.000 dibagi empat. Model dijalankan bergantian agar tidak berebut CPU/RAM. Semua model dimulai dari bobot baru dengan seed yang sama; checkpoint smoke 100 episode tidak dipakai sebagai inisialisasi. Network, reward dense, lawan, optimizer dan jadwal eksplorasi sama. Lawan random/greedy/economic/competitive disampling per kursi setiap pertandingan dan tidak berubah selama pertandingan tersebut. Pool historical self-play belum diimplementasikan.

Default lain: batch 128, replay 100.000 transisi, warmup 2.000 keputusan, update setiap 4 keputusan, gamma .99, Adam .00025, target sync setiap 1.000 update, epsilon 1→.05 selama 100.000 keputusan. PER alpha .6 dan beta .4→1 memakai jadwal keputusan yang sama. Cap pertandingan 100 ronde penuh. Validasi campuran 100 game setiap 500 episode. Setelah tiap model selesai, checkpoint terbaik diuji pada 1.000 game campuran terpisah.

5.000 episode adalah anggaran awal training utama pada GDD, bukan jaminan model sudah kuat. Evaluasi diperlukan untuk menentukan apakah training lebih panjang bermanfaat.

## Background, status, dan stop

Tambahkan `--background` untuk menjalankan antrean dengan log tersimpan:

```bash
python -m experiments.train_all --episodes 5000 --seeds 42 --opponent mixed \
  --output checkpoints/all_models_5k --background
python -m experiments.train_all --output checkpoints/all_models_5k --status
tail -f checkpoints/all_models_5k/ddqn_seed42/terminal.log
```

`suite.log` menampilkan pergantian model; `terminal.log` di folder masing-masing model menampilkan episode, jumlah keputusan, update dan validasi. `training.csv` diperbarui setelah setiap episode. Angka episode bukan jumlah optimizer update. Proses background tetap membutuhkan komputer menyala; sleep/shutdown menghentikan kemajuan.

Stop yang menyimpan checkpoint:

```bash
python -m experiments.train_all --output checkpoints/all_models_5k --stop
```

Antrean menyelesaikan episode aktif, menyimpan `last.pt`, lalu berhenti sebelum model berikutnya. Pada proses foreground, Ctrl+C melakukan hal yang sama. Jika sedang evaluasi akhir, evaluasi dihentikan dan dapat diulang pada resume.

Untuk melanjutkan, jalankan ulang **perintah training dengan setting yang sama**, boleh menambahkan `--background`. Model yang sudah selesai beserta evaluasinya dilewati; model yang terputus dilanjutkan dari `last.pt`. File lock mencegah dua antrean menulis folder yang sama. `plan.json` mengunci konfigurasi agar setting eksperimen tidak berubah diam-diam.

## Lokasi output

```text
checkpoints/all_models_5k/
  plan.json                  # konfigurasi bersama
  suite.json                 # status semua model
  suite.log                  # log antrean background
  comparison.csv             # perbandingan hasil yang sudah selesai
  selected_model.json        # dipilih berdasarkan validasi, bukan final test
  ddqn_seed42/
    config.json
    terminal.log
    training.csv
    validation.jsonl
    summary.json
    last.pt                  # weights, optimizer, RNG, replay; untuk resume
    best.pt                  # checkpoint pilihan validasi; replay tidak disertakan
    evaluation.log
    test.json                # ringkasan + rekaman 1.000 game
  ddqn-per_seed42/...
  ddqn-nstep_seed42/...
  ddqn-per-nstep_seed42/...
```

`comparison.csv` terisi setelah model pertama selesai. `selected_model.json` diberi `provisional: true` sampai semua run selesai. Jangan memilih model berdasarkan hasil final test. Interval win rate memakai bootstrap per deal seed, empat rotasi kursi per deal.

Penyimpanan replay setiap 100 episode menjaga kemampuan resume tanpa menulis seluruh replay setiap 10 episode. Pada crash/padam mendadak, pemulihan dari checkpoint terakhir dapat mengulang hingga sekitar 100 episode; log yang lebih baru dipangkas supaya tidak ada episode ganda. `last.pt` replay penuh sekitar 330 MB per model pada kapasitas 100.000, ditambah file sementara sewaktu menyimpan. `best.pt` jauh lebih kecil. Checkpoint smoke lama tetap tersimpan terpisah.

## Repeated seeds dan anggaran keputusan

Untuk eksperimen dengan tiga seed:

```bash
python -m experiments.train_all --episodes 5000 --seeds 42 43 44 --opponent mixed \
  --output checkpoints/all_models_5k_3seeds --background
```

Total 4 model × 3 seed × 5.000 = **60.000 episode**, plus validasi dan final test. `comparison.csv` menyimpan tiap model dan seed secara terpisah. Runner belum membuat statistik agregat antar training seed.

Jumlah episode sama dapat menghasilkan jumlah keputusan dan update berbeda karena panjang pertandingan berbeda. Jangan mengklaim perbandingan ini memakai anggaran keputusan yang persis sama. Untuk membatasi berdasarkan keputusan:

```bash
python -m experiments.train_all --episodes 50000 --max-decisions 250000 \
  --epsilon-steps 100000 --seeds 42 --opponent mixed \
  --output checkpoints/all_models_250k_decisions --background
```

Antrean berhenti per model ketika anggaran keputusan tercapai **setelah episode aktif selesai** atau ketika batas episode tercapai. Ada kelebihan beberapa keputusan/update pada episode terakhir; periksa jumlah aktual pada hasil sebelum menyimpulkan efektivitas algoritma. Anggaran ini bukan tambahan terhadap run 5k: contoh tersebut membuat run baru di folder baru.

## Completion studies, seed-45 ablations, and reporting

The original 5k suite has completed; `docs/REPORT.md` is generated from actual run artifacts. A separate controlled pilot matches the nominal decision budget across all four models and three initialization seeds:

```bash
python -m experiments.train_all --episodes 50000 --max-decisions 100000 \
  --seeds 42 43 44 --opponent mixed --test-games 1000 \
  --output checkpoints/controlled_100k_3seeds --background
```

The 50,000 episode target is a safety ceiling; the 100k-decision limit normally ends a run around 2,000 episodes. Actual decisions/updates are reported because the active episode completes. Training seeds are `seed + episode`; adjacent initialization seeds share many deal seeds, so the report treats seed uncertainty as exploratory. No controlled run initializes from the earlier 5k weights.

Five separate M1 seed-45 pilots match that nominal 100k budget: dense/full/mixed control; sparse reward; potential reward; zeroed opponent observations; frozen-population opponents. Reproduce each with `--models ddqn --seeds 45 --episodes 50000 --max-decisions 100000 --test-games 1000 --background` plus:

| Condition | Extra options | Output |
|---|---|---|
| Dense control | `--opponent mixed` | `checkpoints/ablation_mixed_100k_seed45` |
| Sparse | `--opponent mixed --reward sparse` | `checkpoints/ablation_sparse_100k_seed45` |
| Potential | `--opponent mixed --reward potential` | `checkpoints/ablation_potential_100k_seed45` |
| Opponent hidden | `--opponent mixed --observation-mode no-opponents` | `checkpoints/ablation_no_opponents_100k_seed45` |
| Population | `--opponent population --opponent-pool checkpoints/frozen_pool/training.json` | `checkpoints/population_100k_seed45` |

Pass each output with `--output`. Run `python -m experiments.freeze_pool` before population training. This freezes non-validation-selected final M1 weights with 40% mixture weight plus fixed heuristics (10/15/15/20%). Final M4 weights form a separate held-out RL opponent and never enter the training pool. Hashes are checked before loading. Endpoints stay fixed for the whole experiment; each match samples and retains its opponents. These are single-seed ablations, not a rigorous repeated-seed reward/population study.

```bash
python -m experiments.tournament --heldout-pool checkpoints/frozen_pool/heldout.json
python -m experiments.strategy_tests --scenarios 40
python -m experiments.progress
python -m experiments.report
```

`experiments.report` exports PNG/PDF curves, hierarchical training-seed/deal-cluster bootstrap summaries, comparison tables and repository documentation. Bootstrap intervals with only three initialization seeds and overlapping training deals have clear limits. Detailed action counters, sampled game records and probe controls remain in `results/`. Validation, final tests, and browser/human matches are kept separate. Several completion studies can run concurrently on CPU; wall-clock throughput and inference latencies are under that workload and are not isolated hardware benchmarks.

The research pipeline remains four-player. The web's user-requested 2/3-player modes reuse the frozen checkpoint with zero-filled absent observation slots. They have gameplay/browser QA, not a separate strength benchmark.

The default queue is sequential. `--jobs 2` or `--jobs 3` permits independent per-run subprocesses when RAM/CPU allow; it is an execution setting excluded from the locked experiment plan. The completion queue resumed with three workers after a graceful checkpoint save. A dedicated integration test verifies identical final weights between sequential and parallel execution and that completed runs are skipped. Stop/resume applies to every active child. Each child owns a distinct run directory; the queue retains its overall file lock and writes aggregate files in the parent process. Evaluation supports `experiments.tournament --workers 2` with separate output locks and atomic per-combination files. None of these concurrency settings changes per-run seeds, budgets, model commands or checkpoint selection.

## CPU dan GPU

Di sesi eksekusi ini PyTorch `collage` belum dapat mengakses CUDA; run 5k pertama memakai CPU satu thread. Untuk terminal yang dapat mengakses GPU, cek:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

Gunakan `--device auto` pada folder eksperimen baru untuk memilih CUDA bila tersedia, atau `--device cuda` untuk mewajibkan GPU. Menginstal ulang PyTorch tidak dilakukan. Belum ada benchmark CPU versus GPU; network kecil dan simulator berjalan di CPU, sehingga GPU belum tentu mempercepat keseluruhan training. Jangan memakai timing smoke sebagai estimasi durasi utama; ukur beberapa ratus episode setelah warmup dari `training.csv`.
