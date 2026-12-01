# Playbook Sesi Tanya Jawab (5 Menit) — Tim `pecutAI` (`STA1581`)

- **Peran Defensif:** `PecutAI` (Penyaji) menjawab pertanyaan resmi dari **Tim Beta** (durasi ketat **5 menit**).
- **Peran Penanya Resmi:** `PecutAI` mengajukan pertanyaan langsung kepada **Tim AlphaAnalytics** dan **Tim Terminator**.
- **Aturan Jawab Cepat:** Gunakan pola 3 langkah (**Kesimpulan → Bukti Numerik → Rujukan Slide/Appendix**), maksimal **45 detik per jawaban**.

---

## Bagian A — Bank Jawaban Defensif Menghadapi Tim Beta (10 Skenario Kritis)

| No | Pertanyaan Kemungkinan dari Beta | Penjawab | Jawaban Ringkas (<= 45 Detik) | Rujukan |
| :---: | :--- | :---: | :--- | :---: |
| 1 | **Mengapa memakai threshold `q = 42%`, bukan `0.50` atau prior latih `18,67%`?** | Pembicara 3 | Metrik Balanced Accuracy menghukum keras bias kelas mayoritas pada threshold `0.50`. Selain itu, pergeseran tanda `X10, X11` mengubah proporsi positif efektif di data uji ke sekitar `42%–43%`, terverifikasi lewat kurva parabola `30%–43%` dan konfirmasi *Late* `EXP_034 (@43%) = 0.89969`. | Slide 9 (`fig4`) |
| 2 | **Bagaimana bukti tidak ada *target leakage* dari kolom `ID`?** | Pembicara 2 | Pada data latih, `ID 1..36598` adalah 100% `Y=0` dan `ID 36599..45000` adalah 100% `Y=1`. Kami langsung menghapus `ID` dari matriks fitur dan mengunci pembagian *Stratified 5-Fold* teracak (`data/cv_folds.parquet`, `seed=1581`) sebelum seluruh transformasi. | Slide 4 & HTML Bab 2 |
| 3 | **Apa itu *Omitted-Variable Bias* (OVB) di sini dan mengapa solusinya krusial?** | Pembicara 2 / 3 | Karena `X10` berkorelasi dengan `X5, X8, X9`, melatih Blok 1 tanpa mengontrol `X10, X11` memaksa model memproksi arah negatif `-X10` (`Corr = -0.1844`). Dengan *8-Round Backfitting SCAD* yang mengunci `H2` di offset, bias OVB hilang dan korelasi pulih ke `+0.1420`. | Slide 6 (`fig3`) & HTML Bab 3 |
| 4 | **Mengapa memisahkan blok (*Block-Decoupled*) daripada membalik `X10, X11` langsung di satu model?** | Pembicara 2 | Membalik `X10, X11` dalam satu pohon (*Quantile-Mirror*) merusak korelasi alami `Corr(X8, X10) = -0.228`, menyebabkan daun pohon OOD dan **Score PSI meledak 74× (`0.2244`)**. Pemisahan blok menjaga seluruh model 100% *in-distribution* (`PSI = 0.0027`). | Slide 6 & Slide 9 |
| 5 | **Bagaimana menjamin model tidak *overfit* ke Public LB (30%)?** | Pembicara 3 | Kami menerapkan uji *Fay-Herriot EBLUP* (`A_hat = 0`) sehingga **nol bobot fitur** di-fit ke Public LB. Buktinya: *shake-up* kami di 70% Private hanya **`-0.00046`** (`0.89928` → `0.89882`), sementara seluruh rival turun `-0.010` s.d. `-0.023`. | Slide 7 (`fig1`) |
| 6 | **Mengapa menggabungkan 5 famili model (`CatBoost`, `LGBM`, `XGB`, `GAM`, `NAM`) alih-alih CatBoost saja?** | Pembicara 3 | CatBoost tunggal mencapai OOF AUC `0.77032`, tetapi menggabungkan pohon *oblivious/leaf/depth-wise* dengan permukaan halus *B-Spline GAM* dan *Two-Tower NAM* (`PSI = 0.0015`) menekan varians batas keputusan sehingga OOF AUC naik ke `0.77051` dan Private LB stabil. | Slide 8 & Appendix A2 |
| 7 | **Bagaimana mekanisme *Two-Tower PyTorch NAM* mencegah OVB?** | Pembicara 3 | Tower 1 memproses `X1..X9` dan Tower 2 memproses `X10, X11` lalu logitnya dijumlahkan simultan dalam satu *loss* biner. Karena gradien kedua tower dihitung serentak, Tower 1 hanya belajar efek langsung (*direct effect*) tanpa mencuri sinyal `X10, X11`. | Slide 8 & Appendix A1 |
| 8 | **Apa arti bisnis pola *Inverted-U* pada `X5, X7` bagi bank dan operator?** | Pembicara 4 | Pelanggan dengan `X5 = 1.0` (100% panggilan sesama operator, 20,3% populasi) cenderung pasif dan rendah konversi ke kanal bank. Sebaliknya, pelanggan lintas-jaringan aktif (`X5, X7` di `0.80–0.98`) dengan pemakaian data dan isi ulang tinggi adalah target utama promosi cashback bank. | Slide 5 & Slide 10 |
| 9 | **Mengapa repositori ini mewajibkan 100% Apache Parquet dan melarang CSV?** | Pembicara 4 | Format biner `.parquet` mencegah kerusakan pemisah desimal/kolom lokal Excel, mempercepat pembacaan 45.000 baris di R (`nanoparquet`), serta menjamin integritas tipe data melalui gatekeeper audit dan verifikasi SHA-256. | Slide 11 & HTML Bab 7 |
| 10 | **Apa hasil *Late Submission* `EXP_034` dan apakah itu dipakai untuk peringkat resmi?** | Pembicara 4 | Tidak. Peringkat resmi #1 tetap `0.89882` dari submission tepat waktu `EXP_033` sebelum 28 Nov 23:59 WIB. `EXP_034 (@43%)` hanya uji konfirmasi ilmiah pasca-tenggat yang meraih `0.89969` (*shake-up positif `+0.00165`*), memvalidasi konsistensi teori kami. | Slide 11 & Appendix A2 |

---

## Bagian B — Bank Pertanyaan Resmi: `PecutAI` sebagai Penanya

### 1. Pertanyaan untuk **Tim AlphaAnalytics** (PIC Penanya: **Pembicara 2**)
*Pilih 1–2 pertanyaan paling relevan dengan isi presentasi mereka (sampaikan <= 30 detik):*
1. **Penanganan Ketimpangan Kelas & Threshold:** *"Pada dataset ini prior kelas positif `Y = 1` hanya 18,67%, sedangkan metrik resmi Kaggle adalah Balanced Accuracy. Bagaimana strategi tim AlphaAnalytics memilih ambang batas (*threshold*) atau pembobotan kelas, dan apakah tim menguji sensitivitas perubahan threshold terhadap skor CV maupun Leaderboard?"*
2. **Validasi & Jebakan Kolom `ID`:** *"Kami melihat urutan `ID` pada data latih terpisah sempurna antara kelas 0 dan kelas 1. Bagaimana tim memastikan tidak ada kebocoran urutan `ID` dalam skema *cross-validation* serta bagaimana perbandingan distribusi skor CV lokal terhadap skor Private LB (`0.69260`)?"*
3. **Cadangan (*Insight* Bisnis):** *"Dari hasil pemodelan tim AlphaAnalytics, fitur perilaku pelanggan mana yang paling dominan membedakan pengguna potensial kanal perbankan, dan bagaimana rekomendasi konkretnya bagi kerja sama operator–bank?"*

### 2. Pertanyaan untuk **Tim Terminator** (PIC Penanya: **Pembicara 3**)
*Pilih 1–2 pertanyaan analitis tingkat lanjut yang sesuai dengan posisi mereka di Rank #2 (`0.87630`):*
1. **Stabilitas Public vs Private (*Shake-Up*):** *"Selamat atas peringkat #2 dengan skor Private `0.87630`. Kami mengamati banyak pendekatan mengalami penurunan (*shake-up*) saat 70% data Private dibuka. Menurut analisis tim Terminator, faktor pemodelan atau *feature engineering* apa yang paling menjaga generalisasi model Anda di Private LB, dan apa sumber utama selisih antara skor Public dan Private?"*
2. **Penanganan Pergeseran Sinyal (`X10, X11`) & *Ensemble*:** *"Bagaimana strategi tim Terminator memodelkan pengaruh fitur frekuensi isi ulang (`X10`) dan mobilitas wilayah (`X11`) dibandingkan fitur perilaku lainnya (`X1`–`X9`), serta bagaimana mekanisme penggabungan (*ensemble*) dan penentuan *threshold* akhir yang digunakan?"*
3. **Cadangan (Implementasi Bisnis):** *"Jika model juara #2 tim Terminator diterapkan oleh operator telekomunikasi, berapa persentase pelanggan teratas yang direkomendasikan untuk ditargetkan dan bagaimana tim memantau potensi *drift* data di produksi?"*
