#!/usr/bin/env Rscript
# ==============================================================================
# STA1581 — Dek Presentasi Revisi (15 Slide Inti + 3 Appendix, 16:9)
#   Sesuai PRD-REVISI-01: Bebas Buzzword, ASD-STE100, Detail ML End-to-End,
#   Identitas Grup Bersih (Tim pecutAI), & Daftar Pustaka Ilmiah.
#   Output: reports/STA1581_Presentasi_pecutAI.html -> .pdf
# ==============================================================================

b64_img <- function(path) {
  raw_bytes <- readBin(path, "raw", file.info(path)$size)
  chars <- strsplit("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", "")[[1]]
  n <- length(raw_bytes)
  pad <- (3 - (n %% 3)) %% 3
  if (pad > 0) raw_bytes <- c(raw_bytes, as.raw(rep(0, pad)))
  m <- matrix(as.integer(raw_bytes), nrow = 3)
  v <- m[1, ] * 65536L + m[2, ] * 256L + m[3, ]
  out <- character(ncol(m) * 4)
  out[seq(1, length(out), 4)] <- chars[bitwShiftR(v, 18L) + 1L]
  out[seq(2, length(out), 4)] <- chars[bitwAnd(bitwShiftR(v, 12L), 63L) + 1L]
  out[seq(3, length(out), 4)] <- chars[bitwAnd(bitwShiftR(v, 6L), 63L) + 1L]
  out[seq(4, length(out), 4)] <- chars[bitwAnd(v, 63L) + 1L]
  if (pad > 0) out[(length(out) - pad + 1):length(out)] <- "="
  paste0("data:image/png;base64,", paste(out, collapse = ""))
}

img1 <- b64_img("reports/figures/fig1_lb_trajectory_public_vs_private.png")
img2 <- b64_img("reports/figures/fig2_eda_inverted_u_and_sign_flip.png")
img3 <- b64_img("reports/figures/fig3_ovb_elimination_proof.png")
img4 <- b64_img("reports/figures/fig4_drift_psi_ks_and_threshold_parabola.png")

slide <- function(label, title, body, dark = FALSE) {
  cls <- if (dark) "slide dark" else "slide"
  paste0(
    '<div class="', cls, '">',
    '<div class="hdr"><span class="tag">STA1581 &bull; Tim pecutAI</span>',
    '<span class="pace">', label, '</span></div>',
    '<h1>', title, '</h1>',
    '<div class="body">', body, '</div>',
    '<div class="ftr">Praktikum Sains Data (STA1581) — IPB University &bull; Tim pecutAI</div>',
    '</div>'
  )
}

slides <- paste0(
  # Slide 1: Cover (Bersih sesuai Komentar #0, #1, #2, #4)
  '<div class="slide cover">',
  '<div class="badge">Tim pecutAI</div>',
  '<h1>Model 2-Blok Bebas Bias untuk Prediksi Pelanggan Kanal Perbankan</h1>',
  '<p class="sub">Penanganan Arah Fitur Terbalik, Eliminasi Bias Variabel Terlewat (OVB), dan Pengujian Stabilitas Skor</p>',
  '<div class="meta"><strong>Tim pecutAI</strong> &bull; Praktikum Sains Data (STA1581) &bull; Departemen Statistika, IPB University</div>',
  '</div>',

  # Slide 2: Hasil Nyata & Pelajaran Utama (Show, Don't Tell)
  slide("Slide 2 / 16", "Hasil Nyata pada Data Uji Penuh (70% Private) &amp; Pelajaran Utama",
    '<div class="kpis">
      <div class="kpi"><div class="v">0.89882 poin</div><div class="l">Balanced Accuracy Data Uji Penuh (70%)</div></div>
      <div class="kpi"><div class="v">+0.02252 poin</div><div class="l">Selisih di Atas Peringkat #2 (0.87630)</div></div>
      <div class="kpi"><div class="v">-0.00046 poin</div><div class="l">Perubahan 30% &rarr; 70% (&asymp; 2 dari 5.000 baris)</div></div>
      <div class="kpi"><div class="v">0.89969 poin</div><div class="l">Uji Konfirmasi Pasca-Tenggat (EXP_034)</div></div>
    </div>
    <div class="grid2">
      <div class="box"><h3>Apa Arti Selisih -0.00046 Poin?</h3>
        <ul>
          <li>Pada sampel uji awal (30% = <code>1.500</code> baris), skor kami <code>0.89928</code> poin. Pada data uji akhir (70% = <code>3.500</code> baris), skor menjadi <code>0.89882</code> poin.</li>
          <li>Seluruh tim lain turun <code>-0.01020</code> hingga <code>-0.02260</code> poin (setara tambahan <code>51&ndash;113</code> salah tebak pada 5.000 baris).</li>
        </ul>
      </div>
      <div class="box"><h3>Pelajaran Praktis bagi Pemodelan</h3>
        <ul>
          <li>Skor tinggi pada sampel kecil (30%) tidak berguna jika model hanya menghafal kebetulan (<em>overfitting</em>).</li>
          <li>Pemisahan blok fitur, penghapusan bias variabel terlewat, dan audit sebaran skor menjaga hasil tetap konsisten pada data baru.</li>
        </ul>
      </div>
    </div>'
  ),

  # Slide 3: Masalah Bisnis, Data, & Definisi Balanced Accuracy (Komentar #8, #31)
  slide("Slide 3 / 16", "Masalah Bisnis, Karakteristik Data, &amp; Definisi Balanced Accuracy",
    '<div class="grid2">
      <div class="box"><h3>Masalah Bisnis &amp; Struktur Data</h3>
        <ul>
          <li><strong>Tujuan Bisnis:</strong> Operator seluler ingin menebak pelanggan pra-bayar mana (<code>Y = 1</code>) yang berpotensi memakai kanal bank (ATM, mobile banking) untuk isi ulang pulsa.</li>
          <li><strong>Data Latih:</strong> <code>45.000</code> pelanggan (fitur <code>X1..X11</code>). Proporsi kelas timpang: <code>Y = 1</code> hanya <strong>18,67%</strong> (<code>8.402</code> baris); <code>Y = 0</code> sebanyak <strong>81,33%</strong> (<code>36.598</code> baris).</li>
          <li><strong>Data Uji:</strong> <code>5.000</code> pelanggan tanpa label (<code>ID 45001..50000</code>).</li>
        </ul>
      </div>
      <div class="box"><h3>Metrik Resmi: Balanced Accuracy (BA)</h3>
        <ul>
          <li><strong>Rumus:</strong> <code>BA = 0.5 &times; (TPR + TNR)</code> dalam poin proporsi <code>0.00000</code> s.d. <code>1.00000</code>.</li>
          <li><code>TPR</code> (<em>Sensitivity</em>) = persentase pengguna bank asli (<code>Y=1</code>) yang berhasil ditangkap. <code>TNR</code> (<em>Specificity</em>) = persentase bukan pengguna (<code>Y=0</code>) yang benar ditolak.</li>
          <li><strong>Mengapa Bukan Akurasi Biasa?</strong> Menebak semua pelanggan <code>0</code> memberi akurasi biasa <code>81,33%</code>, tetapi <code>TPR = 0</code> sehingga <code>BA = 0.50000</code> (setara tebakan acak).</li>
        </ul>
      </div>
    </div>'
  ),

  # Slide 4: Skema Split Data, Kebocoran ID, & Rumus CSI/PSI (Komentar #6, #13, #33)
  slide("Slide 4 / 16", "Validasi Data, Penutupan Kebocoran ID, &amp; Rumus Sebaran Fitur (CSI)",
    '<div class="grid2">
      <div class="box warn"><h3>Skema Split Data &amp; Penghapusan Kolom ID</h3>
        <ul>
          <li><strong>Kebocoran ID:</strong> Di data latih, <code>ID 1..36.598</code> semuanya <code>Y = 0</code> dan <code>ID 36.599..45.000</code> semuanya <code>Y = 1</code>. Di data uji, <code>ID</code> sudah diacak. Maka kolom <code>ID</code> wajib dihapus.</li>
          <li><strong>10-Fold Stratified CV (seed = 1581):</strong> <code>45.000</code> data latih dibagi menjadi 10 lipatan berproporsi seimbang (<code>18,67%</code> positif tiap lipatan).</li>
          <li><strong>Definisi OOF &amp; OOF AUC:</strong> <em>Out-Of-Fold</em> (OOF) adalah prediksi pada 1 lipatan yang tidak ikut melatih model (total <code>45.000</code> prediksi bersih). <strong>OOF AUC</strong> mengukur peluang skor pelanggan <code>Y=1</code> acak lebih tinggi dari <code>Y=0</code> acak (<code>0.50&ndash;1.00</code>).</li>
        </ul>
      </div>
      <div class="box"><h3>Uji Pergeseran Sebaran Fitur (CSI / PSI)</h3>
        <ul>
          <li><strong>Rumus:</strong> <code>CSI = &Sigma;<sub>k=1..10</sub> (p<sub>test,k</sub> &minus; p<sub>train,k</sub>) &times; ln(p<sub>test,k</sub> / p<sub>train,k</sub>)</code></li>
          <li><strong>Arti Simbol:</strong> Data dibagi ke 10 kelompok desil (<code>k = 1..10</code>); <code>p<sub>train,k</sub></code> adalah proporsi baris latih di desil <code>k</code>; <code>p<sub>test,k</sub></code> adalah proporsi baris uji di desil <code>k</code>.</li>
          <li><strong>Acuan Standar:</strong> <code>&lt; 0.10</code> stabil (batas ketat kami <code>&lt; 0.010</code>); <code>0.10&ndash;0.25</code> bergeser sedang; <code>&ge; 0.25</code> bergeser berat.</li>
          <li><strong>Hasil Kami:</strong> Seluruh <code>X1..X11</code> mencatat <strong><code>CSI &le; 0.0032</code></strong>. Jadi sebaran fitur latih dan uji identik.</li>
        </ul>
      </div>
    </div>'
  ),

  # Slide 5: Deduksi & Definisi Masalah Arah Terbalik + Fig 2 (Komentar #7, #8, #32, Baru #0)
  slide("Slide 5 / 16", "Deduksi &amp; Definisi Masalah Arah Fitur Terbalik (X10, X11)",
    paste0('<img class="fig" src="', img2, '">
    <ul>
      <li><strong>Bagaimana Kami Menduganya &amp; Arti <code>P60</code> / <code>BA 0.75190</code>:</strong> Model awal (<code>EXP_020C</code>, <code>OOF AUC = 0.77757</code>) jatuh ke <strong><code>0.47582</code> BA</strong> (<code>47,58%</code>) di data uji meski <code>CSI &le; 0.0032</code>. Regresi invers <code>14</code> submission + ABC-MC menunjuk pembalikan <code>X10</code>. Kami uji 1 aturan tunggal: tebak <code>Y=1</code> jika <code>X10 &ge; P60</code> (<strong>persentil ke-60 = <code>7,3</code> kali isi ulang/bulan</strong>, mencakup <code>2.075</code> pelanggan atau <code>41,5%</code> teratas). Hasilnya langsung <strong><code>BA = 0.75190</code></strong> (rata-rata akurasi kelas <code>1</code> &amp; <code>0</code> mencapai <strong><code>75,19%</code></strong>, jauh di atas acak <code>50%</code>).</li>
      <li><strong>Implikasi &amp; Langkah Lanjutan:</strong> Di data latih, kenaikan <code>X10</code> menurunkan peluang <code>Y=1</code> (bobot negatif); di data uji justru menaikkan peluang <code>Y=1</code> (bobot positif). Saat dicampur dengan <code>X1..X9</code>, bobot keduanya saling meniadakan. <strong>Keputusan:</strong> Hentikan pelatihan gabungan <code>X1..X11</code>; pisahkan <code>X10, X11</code> dari <code>X1..X9</code>.</li>
    </ul>')
  ),

  # Slide 6: Evolusi Lengkap Model & Submission (Komentar #21)
  slide("Slide 6 / 16", "Evolusi Lengkap Pemodelan: Bagaimana Tiap Submission Dihasilkan",
    '<table>
      <thead><tr><th>Eksperimen</th><th>Model &amp; Metode Pembangkit Prediksi</th><th>Public (30%)</th><th>Private (70%)</th><th>Temuan Kunci</th></tr></thead>
      <tbody>
        <tr><td><code>EXP_020C</code></td><td>72 model (GBDT, MLP, SVM, GAM) pada <code>X1..X11</code> 5-Fold CV + <em>Logistic Stacking</em></td><td><code>0.47582</code></td><td><code>0.48100</code></td><td>Skor tinggi di latih (<code>AUC 0.778</code>), gagal karena arah <code>X10, X11</code> terbalik.</td></tr>
        <tr><td><code>EXP_022 Q3</code></td><td>Aturan tunggal tanpa model: <code>Y = 1</code> jika <code>X10 &ge; persentil 60</code> (<code>41,5%</code> positif)</td><td><code>0.75190</code></td><td><code>0.74900</code></td><td>Bukti kausal pertama bahwa <code>X10</code> berarah positif kuat di data uji.</td></tr>
        <tr><td><code>EXP_024F</code></td><td>Kombinasi analitik 6 fitur: <code>&radic;X10, &radic;X11, &radic;X8, &radic;X9, -X5, -X7</code> (Top 35%)</td><td><code>0.85400</code></td><td><code>0.84105</code></td><td>Berhasil balik arah, tetapi rumus linear tidak menangkap pola non-linear.</td></tr>
        <tr><td><code>EXP_025B</code></td><td>GBDT 45k baris di mana nilai <code>X10, X11</code> uji dibalik langsung (<em>Quantile-Mirror</em>)</td><td><em>Ditolak</em></td><td><em>-</em></td><td>Merusak korelasi alami fitur; <code>PSI</code> meledak ke <code>0.2244</code> (cabang asing).</td></tr>
        <tr><td><code>EXP_027B</code></td><td>10-Fold 7-Famili terpisah blok (<code>X1..X9</code> + <code>X5,X7</code> kuadratik) + <code>&radic;X10,11</code> + <code>MM8,9</code> (Top 42%)</td><td><code>0.88666</code></td><td><code>0.88223</code></td><td>Semua cabang pohon in-distribution (<code>PSI = 0.0028</code>), tetapi Blok 1 masih kena OVB.</td></tr>
        <tr><td><code>EXP_028</code></td><td>Regresi OLS menyetel bobot <code>-&radic;X2, -X4</code> ke 22 skor Public LB (tanpa penyusutan)</td><td><code>0.87219</code></td><td><code>0.87015</code></td><td>Membuktikan peringatan <em>Fay-Herriot EBLUP</em>: tuning ke Public LB menurunkan skor.</td></tr>
        <tr><td><code>EXP_030</code></td><td>10-Fold 4-Famili <em>Alternating Backfitting</em> 3 putaran (mengurangi OVB) + Top 41%</td><td><code>0.89867</code></td><td><code>0.89308</code></td><td>Menembus <code>0.898+</code>, tetapi Blok 1B (1 putaran) masih menyisakan bias <code>-0.1036</code>.</td></tr>
        <tr><td><strong><code>EXP_033</code></strong></td><td><strong>10-Fold 5-Famili Konvergen (8 putaran + Two-Tower NAM) + Top 42%</strong></td><td><strong><code>0.89928</code></strong></td><td><strong><code>0.89882</code></strong></td><td><strong>Bias OVB nol (<code>+0.1420</code>), selisih 30%&rarr;70% hanya <code>-0.00046</code>.</strong></td></tr>
      </tbody>
    </table>'
  ),

  # Slide 7: Definisi OVB, Implikasi, & Arsitektur Blok 1 dan Blok 2 (Komentar #9, #10, #11, #20, Baru #1)
  slide("Slide 7 / 16", "Definisi OVB, Implikasinya, &amp; Arsitektur Blok 1 vs Blok 2",
    '<div class="callout"><strong>Apa Itu OVB &amp; Apa Implikasinya (Sehingga Apa)?</strong> <em>Marginal</em> berarti melatih <code>X1..X9</code> tanpa <code>X10, X11</code>. Karena <code>X5</code> (<code>r=+0.224</code>), <code>X8</code> (<code>r=-0.071</code>), dan <code>X9</code> (<code>r=-0.113</code>) berkorelasi dengan <code>X10</code>, membuang <code>X10, X11</code> membuat fitur Blok 1 menyerap arah negatif <code>X10</code>. <strong>Implikasinya:</strong> Saat Blok 1 digabung dengan Blok 2 positif di data uji, bobot negatif tersembunyi di Blok 1 melawan Blok 2 sehingga skor Private tertahan di <code>0.88021</code> (kehilangan <code>+0.01861</code> poin BA). <strong>Penanganan:</strong> Pertahankan <code>X10, X11</code> sebagai kontrol terpisah (<code>Blok 2</code>) saat latih agar Blok 1 bersih (<em>Direct</em>), lalu buang keluaran latih Blok 2 saat uji.</div>
    <table>
      <thead><tr><th>Komponen</th><th>Input (Masukan)</th><th>Proses Pelatihan (45.000 Baris, 10-Fold CV)</th><th>Output, Kriteria Pemilihan, &amp; Peran di Ranking</th></tr></thead>
      <tbody>
        <tr><td><strong>Blok 1A</strong><br>(<code>H1</code> Penuh)</td><td><code>48</code> fitur dari <code>X1..X9</code>: fitur asli, indikator <code>0/1</code>, jarak kuadrat puncak aktif <code>(X5-0.85)<sup>2</sup></code> &amp; <code>(X7-0.85)<sup>2</sup></code>*, rasio, akar, + <code>10</code> fitur kepadatan populasi (GMM/Mahalanobis).</td><td>Dilatih dengan 5 model (<code>CatBoost, LGBM, XGB, GAM, NAM</code>) dengan kontrol <code>Blok 2</code> agar bebas OVB.</td><td>Skor log-odds <code>h1_conv_ens</code> (terpusat di <code>0</code>). Menangkap seluruh sinyal non-linear <code>X1..X9</code>.</td></tr>
        <tr><td><strong>Blok 1B</strong><br>(<code>H1B</code> Inti)</td><td><code>18</code> fitur inti dari <strong><code>X5, X7, X8, X9</code> saja</strong> (kriteria: terkuat secara konsisten di uji Jackknife 20-eq dengan <code>t<sub>JK</sub> = +6.60</code>, tanpa derau <code>X1..X4, X6</code>).</td><td>Dilatih dengan cara sama (5 putaran + GAM + NAM) untuk menghasilkan prediktor bervarians rendah.</td><td>Skor <code>h1b_conv_ens</code>. Dirata-rata <code>50%:50%</code> dengan <code>Blok 1A</code> menjadi <code>B1</code> untuk menekan fluktuasi fitur bising.</td></tr>
        <tr><td><strong>Blok 2</strong><br>(<code>H2 &rarr; B2</code>)</td><td><code>11</code> fitur turunan <code>X10, X11</code> saat latih; hanya <code>&radic;X10</code> dan <code>&radic;X11</code> saat prediksi uji.</td><td>Saat latih: menampung koefisien negatif <code>X10, X11</code> agar <code>H1</code> bersih. Saat uji: skor latih dibuang.</td><td>Diganti skor analitik berarah positif <code>B2 = z(z(&radic;X10) + 0.40&middot;z(&radic;X11))</code> untuk digabung ke skor ranking akhir.</td></tr>
      </tbody>
    </table>
    <div style="font-size:12.2px;color:#475569;">*Asal <code>(X5-0.85)<sup>2</sup></code>: EDA 45k menunjukkan proporsi <code>Y=1</code> tinggi di zona aktif <code>0.40&ndash;0.90</code> (<code>24,3%&ndash;27,2%</code>; mean kasus benar <code>0.927 &lt; 1</code>) lalu anjlok ke <code>11,92%</code> saat <code>X5 = 1.0</code>.</div>'
  ),

  # Slide 8: Detail Pelatihan 5 Model & Hyperparameter (Komentar #10, #15, #16, #17, #18, #33)
  slide("Slide 8 / 16", "Ringkasan 5 Algoritma Pelatihan, Hyperparameter, &amp; Bobot Gabungan",
    '<table>
      <thead><tr><th>Algoritma (Bobot Blok 1)</th><th>Hyperparameter Utama (10-Fold CV)</th><th>Peran &amp; Karakteristik Keputusan</th><th>OOF AUC (45k)</th></tr></thead>
      <tbody>
        <tr><td><strong>1. B-Spline GAM</strong> (<code>15%</code>)</td><td><code>QuantileTransformer</code> + <code>SplineTransformer</code> (5&ndash;6 knots, kubik) + <code>LogisticRegression</code> (<code>C=0.25</code>)</td><td>Regresi logistik serentak dengan kurva polinomial kubik. Memberi titik awal bebas OVB (<code>h2t_g</code>) bagi model pohon.</td><td><code>0.76779</code></td></tr>
        <tr><td><strong>2. CatBoost</strong> (<code>28%</code>)<br><strong>3. LightGBM</strong> (<code>22%</code>)<br><strong>4. XGBoost</strong> (<code>20%</code>)</td><td>CB: <code>depth=6, lr=0.04, l2=6</code> (3 putaran)<br>LGB: <code>leaves=31, lr=0.03, l2=4</code> (8 putaran)<br>XGB: <code>depth=6, eta=0.03, l2=4</code> (4 putaran)</td><td>Tiga arsitektur pohon keputusan (<em>oblivious</em>, <em>leaf-wise</em>, <em>depth-wise</em>) dilatih memakai mekanisme <strong>Offset Bergantian</strong> (dijelaskan rinci pada Slide 9).</td><td><code>0.77032</code> (CB)<br><code>0.76755</code> (LGB)<br><code>0.76621</code> (XGB)</td></tr>
        <tr><td><strong>5. Two-Tower NAM</strong> (<code>15%</code>)</td><td>PyTorch: T1 (<code>128&rarr;64&rarr;1</code>), T2 (<code>48&rarr;24&rarr;1</code>), <code>LayerNorm + SiLU</code>, <code>AdamW lr=2.5e-3, wd=2e-2</code>, <code>20 epoch</code></td><td>Jaringan saraf dua menara terpisah. Memberi kurva keputusan kontinu yang halus (tidak patah seperti tangga pohon).</td><td><code>0.76782</code><br>(<code>PSI=0.0015</code>)</td></tr>
      </tbody>
    </table>
    <div class="callout"><strong>Arti Persentase (<code>70%</code> Pohon + <code>30%</code> Kurva Halus) &amp; Peran Blok 2:</strong> Bobot <code>0.28&middot;CB + 0.22&middot;LGB + 0.20&middot;XGB + 0.15&middot;GAM + 0.15&middot;NAM</code> dipakai untuk merata-ratakan skor log-odds <strong>Blok 1 (<code>H1</code>)</strong> dan <strong>Blok 2 (<code>H2</code>)</strong>. Evaluasi gabungan <strong><code>Joint (H1 + H2)</code></strong> pada 45k data latih mencapai <strong>OOF AUC = <code>0.77051</code></strong> &amp; <strong>Log-Loss = <code>0.41384 nat</code></strong> (<code>nat</code> = satuan kerugian entropi silang berbasis logaritma natural <code>ln</code>; tebakan konstan prior = <code>0.48142 nat</code>). Saat uji, <code>H2</code> (negatif) dibuang dan diganti <code>B2</code> positif.</div>'
  ),

  # Slide 9: Mekanisme Algoritma Input -> Process -> Output (Komentar #12, #14, #19, Baru #2)
  slide("Slide 9 / 16", "Detail Mekanisme Algoritma: Offset Bergantian &amp; Dua Menara (Input &rarr; Proses &rarr; Output)",
    '<div class="grid2">
      <div class="box"><h3>A. Offset Bergantian (GBDT: CatBoost, LGBM, XGB)</h3>
        <ul>
          <li><strong>Input:</strong> Matriks fitur <code>X1..X9</code> (Blok 1), label <code>Y</code>, dan vektor angka tetap <code>offset<sub>i</sub> = b<sub>0</sub> + h2<sub>i</sub></code> (skor Blok 2 putaran sebelumnya yang <strong>dibekukan / tidak diubah</strong>).</li>
          <li><strong>Proses (Langkah Algoritma):</strong>
            1) Hitung peluang sementara <code>p<sub>i</sub> = sigmoid(offset<sub>i</sub> + h1<sub>i</sub>)</code> &amp; sisa galat <code>r<sub>i</sub> = Y<sub>i</sub> &minus; p<sub>i</sub></code>.<br>
            2) Pohon <strong>hanya membelah fitur <code>X1..X9</code></strong> untuk memperkecil <code>r<sub>i</sub></code>; <code>offset<sub>i</sub></code> tetap ditambahkan di luar pohon sehingga <strong>tidak ada cabang campuran (<code>X8 &amp; X10</code>)</strong>.<br>
            3) Pusatkan <code>h1 &larr; h1 &minus; mean(h1)</code>, lalu balik jadikan <code>b<sub>0</sub> + h1<sub>i</sub></code> sebagai <code>offset</code> tetap saat melatih Blok 2 (<code>X10, X11</code>). Ulangi hingga konvergen.</li>
          <li><strong>Output:</strong> Skor terpisah <code>h1</code> (efek langsung <code>X1..X9</code> bebas OVB) &amp; <code>h2</code> (efek <code>X10, X11</code>).</li>
        </ul>
      </div>
      <div class="box"><h3>B. Dua Menara Serentak (Two-Tower PyTorch NAM)</h3>
        <ul>
          <li><strong>Input:</strong> Fitur Blok 1 (<code>Z1</code>) masuk hanya ke <strong>Menara 1</strong>; fitur Blok 2 (<code>Z2</code>) masuk hanya ke <strong>Menara 2</strong> (tidak ada jalur koneksi silang antar menara).</li>
          <li><strong>Proses (Langkah Algoritma):</strong>
            1) Menara 1 mengeluarkan <strong>1 angka skalar log-odds <code>h1<sub>i</sub></code></strong>; Menara 2 mengeluarkan <strong>1 angka skalar <code>h2<sub>i</sub></code></strong>.<br>
            2) <strong>Yang dijumlahkan adalah angka skalar keluarannya</strong> (bukan bobot jaringannya): <code>&eta;<sub>i</sub> = bias + h1<sub>i</sub> + h2<sub>i</sub></code>.<br>
            3) Hitung <code>BCEWithLogitsLoss(&eta;<sub>i</sub>, Y<sub>i</sub>)</code> dan perbarui bobot kedua menara serentak lewat <em>backpropagation</em>.</li>
          <li><strong>Output:</strong> Skor kontinu halus <code>h1<sub>nam</sub></code> (<code>OOF AUC = 0.76782</code>, <code>PSI = 0.0015</code>) tanpa lompatan tangga pohon.</li>
        </ul>
      </div>
    </div>'
  ),

  # Slide 10: Bukti Eliminasi OVB + Standar Acuan (Komentar #22, #23, #24)
  slide("Slide 10 / 16", "Bukti Bias OVB Hilang: Tolok Ukur Matematis Model Simultan",
    paste0('<img class="fig" src="', img3, '">
    <ul>
      <li><strong>Beda <em>Marginal</em> vs <em>Direct</em> (Panel A) &amp; Arti Sumbu (Panel B):</strong> <strong>Marginal (oranye)</strong> = regresi <code>Y ~ X1..X9</code> <em>tanpa</em> <code>X10, X11</code> (koefisien ikut tercemar efek negatif <code>X10</code>); <strong>Direct (biru)</strong> = regresi <code>Y ~ X1..X9 + X10 + X11</code> (efek murni <code>X1..X9</code> saat <code>X10, X11</code> ditahan konstan). Sumbu <code>Corr(H1, +&radic;X10)</code> adalah korelasi skor Blok 1 terhadap <code>&radic;X10</code> di <code>45.000</code> baris latih.</li>
      <li><strong>Siapa yang Menentukan Bersih vs Tercemar?</strong> Tolok ukur objektif adalah <strong>model simultan serentak bebas-OVB</strong> (<code>Joint B-Spline GAM = +0.1674</code>, <code>R GLM Direct = +0.1465</code>, <code>Two-Tower NAM = +0.1352</code>). Nilai alami ketika <code>X10</code> dikontrol berada di rentang <strong><code>+0.135</code> s.d. <code>+0.167</code></strong>. Model <em>marginal</em> tanpa kontrol <code>X10</code> (<code>EXP_029</code>) jatuh ke <strong><code>-0.1844</code></strong> karena mencuri efek negatif <code>-X10</code>; <code>EXP_033</code> pulih tepat ke standar (<strong><code>+0.1420</code></strong>).</li>
    </ul>')
  ),

  # Slide 11: Penggabungan Aditif Skor Positif & Contoh Sederhana (Komentar #25, #26)
  slide("Slide 11 / 16", "Penggabungan Aditif Skor (S_final) &amp; Cara Penentuan Kelas 1 vs 0",
    '<div class="callout"><strong>Penggabungan Aditif (Penjumlahan Berbobot Skala z-score):</strong> <code>S_final = z( z(B1 + 2.0&middot;B2) + 0.8&middot;MM8 + 0.8&middot;MM9 )</code>.<br>
    <strong>Mengapa pakai skor <code>S</code> (bukan peluang <code>P</code>)?</strong> Setelah <code>B2</code> dibalik agar cocok dengan data uji, titik potong peluang latih tidak lagi berlaku. Metrik BA hanya bergantung pada urutan peringkat; skor z-score menjaga seluruh komponen setara (rata-rata <code>0</code>, simpangan baku <code>1</code>).</div>
    <table>
      <thead><tr><th>Langkah Hitungan (Contoh Data Uji Nyata)</th><th>Pelanggan A (<code>ID=45165</code>)</th><th>Pelanggan B (<code>ID=45060</code>)</th><th>Cara Kerja Hitungan</th></tr></thead>
      <tbody>
        <tr><td>Fitur Masukan Utama</td><td><code>X5=0.84, X8=1060 MB, X10=9.7</code></td><td><code>X5=1.00, X8=0 MB, X10=3.3</code></td><td>A aktif data &amp; isi ulang; B pasif &amp; nol data.</td></tr>
        <tr><td>1. Blok 1 Bersih (<code>B1</code>) &amp; Blok 2 Positif (<code>B2</code>)</td><td><code>B1 = +1.34</code> | <code>B2 = +0.82</code></td><td><code>B1 = -1.75</code> | <code>B2 = -0.86</code></td><td>Diukur dalam satuan z-score (<code>z = (x - &mu;<sub>train</sub>) / &sigma;<sub>train</sub></code>).</td></tr>
        <tr><td>2. Interaksi <code>MM8</code> &amp; <code>MM9</code> (<code>max</code> OR + <code>min</code> AND)</td><td><code>MM8 = +0.92</code> | <code>MM9 = +1.52</code></td><td><code>MM8 = -1.32</code> | <code>MM9 = -1.35</code></td><td>Mis. <code>max(z8,z10)</code> tinggi jika salah satu kuat; <code>min</code> tinggi jika keduanya kuat.</td></tr>
        <tr><td><strong>3. Skor Akhir <code>S_final</code> &amp; Pemotongan Kelas</strong></td><td><strong><code>+1.35</code> &ge; <code>+0.0906</code> &rarr; <code>Y = 1</code></strong></td><td><strong><code>-1.52</code> &lt; <code>+0.0906</code> &rarr; <code>Y = 0</code></strong></td><td><strong>Urutkan 5.000 baris &rarr; ambil 2.100 teratas (42%)</strong>; batas jatuh di <code>+0.0906</code>.</td></tr>
      </tbody>
    </table>'
  ),

  # Slide 12: Umpan Balik Submission & Anti-Overfit Fay-Herriot EBLUP + Fig 1 (Komentar #27, #28)
  slide("Slide 12 / 16", "Siklus Umpan Balik Submission &amp; Anti-Overfit Fay-Herriot EBLUP",
    paste0('<img class="fig" src="', img1, '">
    <ul>
      <li><strong>Cara Mengumpulkan Informasi Iterasi Sebelumnya:</strong> Tiap submission ke-<code>m</code> (<code>m = 1..22</code>) memberi vektor prediksi biner <code>Y<sup>(m)</sup></code> dan skor Public <code>BA<sup>(m)</sup></code> (<code>1.500</code> baris). Kami meregresikan selisih skor <code>BA<sup>(m)</sup> - 0.50</code> terhadap fitur kandidat baru untuk menguji apakah sinyal tambahan benar-benar menjelaskan kenaikan skor atau hanya kebetulan.</li>
      <li><strong>Ukuran Fay-Herriot EBLUP &amp; Mengapa Bekerja:</strong> Metode ini membandingkan <strong>varians sinyal nyata (&Acirc;)</strong> terhadap <strong>varians galat sampel 1.500 baris (D<sub>j</sub> = SE<sub>JK</sub><sup>2</sup>)</strong> lalu menghitung bobot percaya <code>&gamma;<sub>j</sub> = &Acirc; / (&Acirc; + D<sub>j</sub>)</code>. Karena <strong><code>&Acirc; = 0.00000</code></strong>, maka <code>&gamma;<sub>j</sub> = 0%</code> (bobot koreksi disusutkan ke nol). Saat <code>EXP_028</code> memaksa tanpa penyusutan, skor langsung jatuh <code>-0.01447</code> poin BA.</li>
    </ul>')
  ),

  # Slide 13: Validasi Lokal (PSI, KS) & Ambang Batas 42% + Fig 4 (Komentar #29, #33)
  slide("Slide 13 / 16", "Audit Validasi Lokal (PSI &amp; KS-Drift) serta Pemilihan Ambang Batas 42%",
    paste0('<img class="fig" src="', img4, '">
    <ul>
      <li><strong>Definisi Matematis &amp; Dinamika:</strong> Input = vektor skor <code>45.000</code> latih vs <code>5.000</code> uji. <strong>PSI</strong> = <code>&Sigma;(p<sub>test,k</sub>-p<sub>train,k</sub>)ln(p<sub>test,k</sub>/p<sub>train,k</sub>)</code> (beda proporsi 10 desil). <strong>KS-Drift</strong> = <code>sup<sub>x</sub>|F<sub>train</sub>(x) - F<sub>test</sub>(x)|</code> (selisih kurva kumulatif terbesar). <strong>Implikasi:</strong> Model dengan <code>PSI &ge; 0.010</code> atau <code>KS &ge; 0.020</code> langsung ditolak di lokal tanpa memakai kuota Kaggle (<code>EXP_025B</code> = <code>0.2244</code> ditolak; <code>EXP_033</code> = <code>0.00268</code> &amp; <code>0.01442</code> lolos).</li>
      <li><strong>Interpretasi Grafik:</strong> Panel A menunjukkan skor Public (30%) dan Private (70%) bergerak sejajar dan memuncak pada <code>q = 42%&ndash;43%</code>. Panel B membandingkan <code>PSI</code> model gagal <code>EXP_025B</code> terhadap seluruh model 2-blok yang stabil di bawah batas <code>0.0100</code>.</li>
    </ul>')
  ),

  # Slide 14: Implikasi Bisnis Nyata untuk Telko & Bank (Komentar #31)
  slide("Slide 14 / 16", "Implikasi Bisnis untuk Kerja Sama Operator Telekomunikasi &amp; Bank",
    '<div class="grid2">
      <div class="box"><h3>1. Mengapa Promo Difokuskan ke Top 42%?</h3>
        <ul>
          <li><strong>Efisiensi Biaya Akuisisi:</strong> Bank dan operator tidak perlu mengirim promo <em>cashback</em> ke seluruh <code>100%</code> pelanggan (<code>58%</code> terbawah memiliki propensitas rendah).</li>
          <li><strong>Arti <code>BA = 0.89882</code> bagi Bisnis:</strong> Rata-rata kemampuan model menangkap calon pengguna kanal bank (<em>Sensitivity</em>) dan menyaring pelanggan yang tidak berminat (<em>Specificity</em>) mencapai <code>89,88%</code>.</li>
          <li><strong>Dampak Langsung:</strong> Menargetkan <code>2.100</code> pelanggan teratas (<code>42%</code>) memaksimalkan konversi transaksi isi ulang perbankan sekaligus menjaga anggaran promosi tetap hemat.</li>
        </ul>
      </div>
      <div class="box"><h3>2. Segmentasi Profil &amp; Pemantauan Produksi</h3>
        <ul>
          <li><strong>Profil Prioritas:</strong> Pelanggan di zona aktif lintas-jaringan (<code>X5, X7</code> di rentang <code>0.80&ndash;0.98</code>) yang juga rutin memakai paket data (<code>X8, X9</code>) dan sering isi ulang (<code>X10</code>).</li>
          <li><strong>Segmen yang Dihindari:</strong> Pelanggan di batas tepat <code>X5 = 1.0</code> dan <code>X8 = 0</code> (data latih menunjukkan tingkat adopsi rendah <code>11,92%</code>).</li>
          <li><strong>Sistem Peringatan Dini:</strong> Terapkan pantauan otomatis <code>PSI &gt; 0.010</code> dan <code>KS &gt; 0.020</code> di sistem produksi agar pergeseran perilaku pelanggan terdeteksi sebelum kampanye merugi.</li>
        </ul>
      </div>
    </div>'
  ),

  # Slide 15: Reproduksibilitas & Penutup (Komentar #30, #33)
  slide("Slide 15 / 16", "Validasi Reproduksibilitas, Konfirmasi Akhir, &amp; Penutup",
    '<div class="grid2">
      <div class="box"><h3>Alur Reproduksibilitas &amp; Tata Kelola</h3>
        <ul>
          <li><strong>100% R &amp; Apache Parquet:</strong> Seluruh data, prediksi OOF/Test, dan buku besar eksperimen memakai format <code>.parquet</code> (<code>0</code> file <code>.csv</code> di repositori).</li>
          <li><strong>Gerbang Validasi Otomatis:</strong> Memastikan <code>5.000</code> baris, <code>ID 45001..50000</code>, nilai biner <code>{0,1}</code>, bebas <code>NA</code>, serta verifikasi hash <code>SHA-256</code>.</li>
          <li><strong>Verifikasi Laporan HTML:</strong> Kode R di laporan merekonstruksi skor <code>EXP_033</code> dengan kecocokan <strong><code>100% Exact Match</code></strong> terhadap submission akhir.</li>
        </ul>
      </div>
      <div class="box"><h3>Ringkasan Sebab&ndash;Akibat &amp; Penutup</h3>
        <ul>
          <li><strong>Rantai Solusi:</strong> Hapus kebocoran <code>ID</code> &rarr; Deduksi arah terbalik <code>X10, X11</code> &rarr; Pisah 2 blok &amp; hapus bias OVB lewat 5 model (<code>SCAD + Two-Tower NAM</code>) &rarr; Gabung aditif z-score &rarr; Uji <code>EBLUP/PSI/KS</code> &rarr; Pilih Top <code>42%</code>.</li>
          <li><strong>Konfirmasi Konsistensi:</strong> Skor uji 70% Private mencapai <code>0.89882</code> poin (dan uji pasca-tenggat <code>EXP_034 @43%</code> mencapai <code>0.89969</code> poin).</li>
          <li><strong>Terima Kasih!</strong> Tim <strong>pecutAI</strong> siap menjawab pertanyaan dari <strong>Tim Beta</strong>.</li>
        </ul>
      </div>
    </div>',
    dark = TRUE
  ),

  # Slide 16: Daftar Pustaka & Sumber Ilmiah
  slide("Slide 16 / 16", "Daftar Pustaka &amp; Sumber Praktik Ilmiah",
    '<div class="grid2" style="font-size:13.5px;line-height:1.4;">
      <div>
        <ul>
          <li><strong>Omitted-Variable Bias (OVB):</strong> Cinelli, C., &amp; Hazlett, C. (2020). <em>Making Sense of Sensitivity: Extending Omitted Variable Bias</em>. JRSS Series B, 82(1), 39&ndash;67.</li>
          <li><strong>GAM, B-Splines, &amp; Backfitting:</strong> Hastie, T., &amp; Tibshirani, R. (1990). <em>Generalized Additive Models</em>. Chapman &amp; Hall / CRC.</li>
          <li><strong>Neural Additive Models (NAM):</strong> Agarwal, R., et al. (2021). <em>Neural Additive Models: Interpretable ML with Neural Nets</em>. NeurIPS 34.</li>
          <li><strong>Arsitektur Two-Tower:</strong> Yi, X., et al. (2019). <em>Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations</em>. ACM RecSys.</li>
          <li><strong>Gradient Boosted Trees:</strong> Chen &amp; Guestrin (2016) [<em>XGBoost</em>, KDD]; Ke et al. (2017) [<em>LightGBM</em>, NeurIPS]; Prokhorenkova et al. (2018) [<em>CatBoost</em>, NeurIPS].</li>
          <li><strong>Balanced Accuracy &amp; Thresholding:</strong> Brodersen et al. (2010), ICPR; Elkan (2001), IJCAI.</li>
        </ul>
      </div>
      <div>
        <ul>
          <li><strong>Population Stability Index (PSI/CSI):</strong> Siddiqi, N. (2006/2017). <em>Credit Risk Scorecards</em>; Yurdakul, B. &amp; Naranjo, J. (2020). <em>Statistical Properties of PSI</em>.</li>
          <li><strong>Uji Kolmogorov-Smirnov (KS):</strong> Massey, F. J. Jr. (1951). <em>The Kolmogorov-Smirnov Test for Goodness of Fit</em>. JASA, 46(253), 68&ndash;78.</li>
          <li><strong>Fay-Herriot EBLUP:</strong> Fay, R. E., &amp; Herriot, R. A. (1979). JASA, 74(366), 269&ndash;277; Rao, J. N. K., &amp; Molina, I. (2015). <em>Small Area Estimation</em> (2nd ed.), Wiley.</li>
          <li><strong>Dataset &amp; Concept Shift:</strong> Moreno-Torres, J. G., et al. (2012). <em>A unifying view on dataset shift in classification</em>. Pattern Recognition, 45(1), 521&ndash;530.</li>
          <li><strong>Cross-Validation &amp; Stacking:</strong> Kohavi, R. (1995), IJCAI; Wolpert, D. H. (1992), Neural Networks.</li>
          <li><strong>Satuan nat &amp; Bahasa Teknis:</strong> Shannon, C. E. (1948), Bell Syst. Tech. J.; ASD-STE100.</li>
        </ul>
      </div>
    </div>'
  ),

  # Appendix A1: Kamus Lengkap Metrik & Satuan
  slide("Appendix A1", "Appendix A1: Kamus Lengkap Metrik, Definisi, Satuan, &amp; Batas Aman",
    '<table>
      <thead><tr><th>Metrik</th><th>Apa yang Diukur?</th><th>Satuan &amp; Rentang</th><th>Batas / Target</th><th>Hasil EXP_033</th></tr></thead>
      <tbody>
        <tr><td><strong>Balanced Accuracy (BA)</strong></td><td>Rata-rata akurasi menebak kelas <code>1</code> (TPR) dan <code>0</code> (TNR)</td><td>Poin proporsi (<code>0.00&ndash;1.00</code>)</td><td><code>&gt; 0.50000</code> (acak)</td><td><strong><code>0.89882</code> poin</strong> (Private)</td></tr>
        <tr><td><strong>OOF ROC AUC (45k)</strong></td><td>Peluang skor acak <code>Y=1 &gt; Y=0</code> pada prediksi lipatan luar</td><td>Peluang (<code>0.50&ndash;1.00</code>)</td><td>Makin mendekati <code>1</code></td><td><strong><code>0.77051</code></strong> (5 famili)</td></tr>
        <tr><td><strong>Log-Loss (OOF 45k)</strong></td><td>Penalti galat probabilitas memakai logaritma natural (ln)</td><td><code>nat</code> (<code>&ge; 0</code>)</td><td><code>&lt; 0.48142</code> (konstan)</td><td><strong><code>0.41384</code> nat</strong></td></tr>
        <tr><td><strong>Score PSI / CSI</strong></td><td>Divergensi sebaran 10 desil antara latih (45k) vs uji (5k)</td><td>Indeks tanpa dimensi (<code>&ge; 0</code>)</td><td>Ketat <code>&lt; 0.0100</code></td><td><strong><code>0.00268</code></strong> (PASS)</td></tr>
        <tr><td><strong>KS-Drift</strong></td><td>Jarak maksimum kurva kumulatif skor latih vs uji</td><td>Proporsi (<code>0.00&ndash;1.00</code>)</td><td>Ketat <code>&lt; 0.0200</code> (<code>2%</code>)</td><td><strong><code>0.01442</code></strong> (<code>1,44%</code>, PASS)</td></tr>
        <tr><td><strong>Fay-Herriot &gamma;</strong></td><td>Bobot percaya pada koreksi sampel kecil Public LB (1.500 baris)</td><td>Proporsi (<code>0%&ndash;100%</code>)</td><td><code>0%</code> bila <code>&Acirc; = 0</code></td><td><strong><code>0%</code></strong> (anti-overfit)</td></tr>
      </tbody>
    </table>'
  ),

  # Appendix A2: Ringkasan 5 Famili & Klasemen Akhir
  slide("Appendix A2", "Appendix A2: Ringkasan 5 Famili Model &amp; Klasemen Akhir 5 Tim",
    '<div class="grid2">
      <div>
        <table>
          <thead><tr><th>Famili Model (10-Fold)</th><th>Bobot</th><th>OOF AUC</th><th>Corr(H1, +&radic;X10)</th><th>PSI H1</th></tr></thead>
          <tbody>
            <tr><td>CatBoost (Offset 3-Rd)</td><td>28%</td><td><code>0.77032</code></td><td><code>+0.1495</code></td><td><code>0.0033</code></td></tr>
            <tr><td>LightGBM (Offset 8-Rd)</td><td>22%</td><td><code>0.76755</code></td><td><code>+0.1172</code></td><td><code>0.0028</code></td></tr>
            <tr><td>XGBoost (Offset 4-Rd)</td><td>20%</td><td><code>0.76621</code></td><td><code>+0.1364</code></td><td><code>0.0018</code></td></tr>
            <tr><td>B-Spline GAM (Serentak)</td><td>15%</td><td><code>0.76779</code></td><td><code>+0.1674</code></td><td><code>0.0027</code></td></tr>
            <tr><td>Two-Tower NAM (Serentak)</td><td>15%</td><td><code>0.76782</code></td><td><code>+0.1352</code></td><td><code>0.0015</code></td></tr>
            <tr><td><strong>Gabungan Blok 1</strong></td><td><strong>100%</strong></td><td><strong><code>0.77051</code></strong></td><td><strong><code>+0.1420</code></strong></td><td><strong><code>0.0027</code></strong></td></tr>
          </tbody>
        </table>
      </div>
      <div>
        <table>
          <thead><tr><th>Rank</th><th>Tim Peserta</th><th>Private (70%)</th><th>Selisih 30%&rarr;70%</th></tr></thead>
          <tbody>
            <tr><td><strong>#1</strong></td><td><strong>pecutAI</strong></td><td><strong><code>0.89882</code></strong></td><td><strong><code>-0.00046</code></strong></td></tr>
            <tr><td>#2</td><td>Terminator-Paralel2</td><td><code>0.87630</code></td><td><code>-0.01020</code></td></tr>
            <tr><td>#3</td><td>DataAlchemists</td><td><code>0.82790</code></td><td><code>-0.01716</code></td></tr>
            <tr><td>#4</td><td>Beta-Paralel2</td><td><code>0.81703</code></td><td><code>-0.02260</code></td></tr>
            <tr><td>#5</td><td>AlphaAnalytics-Paralel2</td><td><code>0.69260</code></td><td><code>-0.01345</code></td></tr>
          </tbody>
        </table>
      </div>
    </div>'
  ),

  # Appendix A3: Alur Validasi Lokal Sebelum Ke Kaggle
  slide("Appendix A3", "Appendix A3: Dinamika Validasi Lokal 5-Gerbang Sebelum Kirim ke Kaggle",
    '<table>
      <thead><tr><th>Gerbang Lokal</th><th>Input Pemeriksaan</th><th>Syarat Lulus (PASS)</th><th>Tindakan Jika Gagal (0 Kuota Terbuang)</th></tr></thead>
      <tbody>
        <tr><td><strong>1. Validasi CV (45k)</strong></td><td>Prediksi OOF 10-Fold Stratified CV</td><td><code>OOF AUC &ge; 0.770</code> &amp; <code>Log-Loss</code> membaik</td><td>Perbaiki fitur/hyperparameter di lokal; jangan submit.</td></tr>
        <tr><td><strong>2. Uji Kebersihan OVB</strong></td><td>Korelasi <code>Corr(H1, +&radic;X10)</code></td><td>Berada di rentang standar simultan (<code>+0.135..+0.167</code>)</td><td>Tambah putaran <em>backfitting</em> agar <code>H2</code> menyerap bias penuh.</td></tr>
        <tr><td><strong>3. Gerbang PSI &amp; KS</strong></td><td>Distribusi skor <code>S_final</code> latih vs uji</td><td><code>PSI &lt; 0.0100</code> dan <code>KS &lt; 0.0200</code></td><td>Tolak model (seperti <code>EXP_025B</code> <code>0.2244</code>) karena risiko <em>OOD</em>.</td></tr>
        <tr><td><strong>4. Uji Konsistensi 24-Eq</strong></td><td>24 skor Public LB historis + 300 <em>Teacher</em> terkalibrasi</td><td>Urutan historis cocok &amp; <code>Priv70 VaR5</code> tertinggi</td><td>Sesuaikan bobot gabungan / ambang batas <code>q</code> di lokal.</td></tr>
        <tr><td><strong>5. Gatekeeper Parquet</strong></td><td>Berkas <code>.parquet</code> akhir (<code>ID, Y</code>)</td><td><code>5.000</code> baris, <code>0</code> NA, biner <code>{0,1}</code>, <code>0</code> file CSV</td><td>Blokir pengiriman; perbaiki skema data sebelum meminta izin submit.</td></tr>
      </tbody>
    </table>'
  )
)

deck_html <- paste0('<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<title>Presentasi STA1581 — Tim pecutAI</title>
<style>
  @page { size: 13.333in 7.5in; margin: 0; }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; font-family: "Segoe UI", system-ui, sans-serif; background: #e2e8f0; color: #0f172a; }
  .slide {
    width: 13.333in; height: 7.5in; background: #ffffff; position: relative;
    padding: 0.40in 0.60in 0.50in; display: flex; flex-direction: column;
    page-break-after: always; break-after: page; overflow: hidden;
  }
  .slide.cover {
    background: linear-gradient(135deg, #0f172a 0%, #134e4a 55%, #0f766e 100%);
    color: #fff; justify-content: center; padding: 0.9in 1.0in;
  }
  .slide.dark { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: #f8fafc; }
  .cover .badge { display:inline-block; background:#10b981; color:#052e16; font-weight:800; font-size:16px; padding:8px 20px; border-radius:999px; letter-spacing:.04em; margin-bottom:24px; width:fit-content; }
  .cover h1 { font-size:41px; line-height:1.18; margin:0 0 18px; color:#fff; border:none; }
  .cover .sub { font-size:20px; color:#cbd5e1; margin:0 0 38px; line-height:1.45; }
  .cover .meta { font-size:17px; color:#99f6e4; border-top:1px solid rgba(255,255,255,.25); padding-top:18px; }
  .hdr { display:flex; justify-content:space-between; font-size:13px; font-weight:600; color:#0f766e; margin-bottom:8px; }
  .slide.dark .hdr { color:#5eead4; }
  h1 { font-size:24px; margin:0 0 10px; color:#0f172a; border-bottom:3px solid #0f766e; padding-bottom:6px; }
  .slide.dark h1 { color:#fff; border-color:#14b8a6; }
  .body { flex:1; font-size:15.5px; line-height:1.42; }
  .body ul { margin:5px 0; padding-left:20px; }
  .body li { margin-bottom:7px; }
  .kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:6px 0 16px; }
  .kpi { background:#f0fdfa; border:2px solid #99f6e4; border-radius:12px; padding:12px 10px; text-align:center; }
  .kpi .v { font-size:23px; font-weight:800; color:#0f766e; }
  .kpi .l { font-size:12.5px; color:#334155; margin-top:4px; font-weight:600; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:18px; margin-top:6px; }
  .box { background:#f8fafc; border:1px solid #cbd5e1; border-radius:12px; padding:14px 18px; }
  .slide.dark .box { background:rgba(255,255,255,.07); border-color:rgba(94,234,212,.35); }
  .box.warn { background:#fef2f2; border-color:#fca5a5; }
  .box h3 { margin:0 0 8px; font-size:17px; color:#0f766e; }
  .slide.dark .box h3 { color:#5eead4; }
  .box.warn h3 { color:#b91c1c; }
  table { width:100%; border-collapse:collapse; margin:6px 0 10px; font-size:13.2px; }
  th, td { padding:6.5px 9px; border-bottom:1px solid #cbd5e1; text-align:left; vertical-align:top; }
  th { background:#0f172a; color:#fff; }
  .callout { background:#f0fdfa; border-left:5px solid #0f766e; padding:9px 14px; border-radius:8px; font-size:14.2px; margin:5px 0 9px; }
  img.fig { width:100%; max-height:3.65in; object-fit:contain; border:1px solid #e2e8f0; border-radius:10px; margin-bottom:7px; background:#fff; }
  code { background:#e2e8f0; padding:1px 5px; border-radius:4px; font-size:12.8px; color:#0f172a; }
  th code { background:rgba(255,255,255,.22); color:#fff; }
  .slide.dark code { background:rgba(255,255,255,.18); color:#fff; }
  .ftr { position:absolute; bottom:0.18in; left:0.60in; right:0.60in; font-size:11.5px; color:#64748b; border-top:1px solid #e2e8f0; padding-top:5px; }
  .slide.dark .ftr { color:#94a3b8; border-color:rgba(255,255,255,.15); }
</style>
</head>
<body>', slides, '</body></html>')

writeLines(deck_html, "reports/STA1581_Presentasi_pecutAI.html", useBytes = TRUE)
cat("[OK] Slide HTML 18 halaman (15 inti + 3 Appendix, 16:9) tersimpan di reports/STA1581_Presentasi_pecutAI.html\n")
