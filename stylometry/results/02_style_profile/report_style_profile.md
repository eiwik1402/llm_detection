
### 0. Cấu hình

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `RUN_POS` | True |  |
| `N_POS` | 400 |  |
| `D_THRESHOLDS` | [0.2, 0.5, 0.8] |  |
| `PROFILE_T` | 0.3 |  |
| `NGRAM_RANGE` | [1, 3] |  |
| `NGRAM_MIN_DF` | 20 |  |
| `LOGODDS_Z` | 3 |  |
| `SEED` | 42 |  |

### 0. Môi trường

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `python` | 3.13.18 |  |
| `numpy` | 2.1.3 |  |
| `pandas` | 2.3.3 |  |
| `scikit-learn` | 1.6.1 |  |

### 1. Dữ liệu đầu vào

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `MAX_TOKENS` | 300 | từ dataset_validation |
| `MIN_TOKENS` | 80 | từ dataset_validation |
| `CUT_AT_SENT` | True | từ dataset_validation |
| `MAX_LEN_GAP` | 0.15 | từ dataset_validation |
| `N_TRAIN_PAIRS` | None | từ dataset_validation |
| `N_VAL_PAIRS` | 5000 | từ dataset_validation |
| `DROP_NEAR_DUP` | True | từ dataset_validation |
| `DROP_DEGENERATE` | False | từ dataset_validation |
| `n_pairs` | {"tr": 38337, "va": 4831, "te": 6332} | tr/va = Sailor2, te = Gemma |

### 2. Đặc trưng và phân phối

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `n_features` | 98 | LR/HGB của detector dùng cùng bộ này |
| `n_texts` | {"tr": 76674, "va": 9662, "te": 12664} |  |
| `n_features_absd_ge_0.2` | {"sailor": 33, "gemma": 44} | effect size nhỏ |
| `n_features_absd_ge_0.5` | {"sailor": 9, "gemma": 12} | effect size vừa |
| `n_features_absd_ge_0.8` | {"sailor": 4, "gemma": 1} | effect size lớn |
| `flip_fraction` | 0.3636 | tỉ lệ đặc trưng có |d_sailor|>0.2 đổi chiều giữa Sailor2 và Gemma |
| `d_mtld` | {"human": 139.3967, "sailor": 238.4691, "gemma": 124.4647, "d_sailor": 1.5481, "d_gemma": -0.3415, "ks_sailor": 0.6019, "ks_gemma": 0.1856} | độ đa dạng từ vựng (MTLD) |
| `d_hapax` | {"human": 0.4173, "sailor": 0.5391, "gemma": 0.361, "d_sailor": 1.2877, "d_gemma": -0.6313, "ks_sailor": 0.5585, "ks_gemma": 0.2952} | tỉ lệ từ chỉ xuất hiện 1 lần |
| `d_ttr` | {"human": 0.6152, "sailor": 0.7088, "gemma": 0.5704, "d_sailor": 1.2515, "d_gemma": -0.5886, "ks_sailor": 0.5483, "ks_gemma": 0.3005} | độ đa dạng từ vựng (TTR) |
| `d_rep_2gram` | {"human": 0.2065, "sailor": 0.1645, "gemma": 0.2957, "d_sailor": -0.4248, "d_gemma": 0.8917, "ks_sailor": 0.2346, "ks_gemma": 0.4127} | lặp cụm 2 âm tiết |
| `d_yule_k` | {"human": 64.3208, "sailor": 42.9476, "gemma": 72.496, "d_sailor": -0.813, "d_gemma": 0.2943, "ks_sailor": 0.4987, "ks_gemma": 0.2693} | mức tập trung từ vựng (Yule's K) |
| `d_rep_3gram` | {"human": 0.0847, "sailor": 0.0746, "gemma": 0.1535, "d_sailor": -0.1216, "d_gemma": 0.7953, "ks_sailor": 0.1003, "ks_gemma": 0.4105} | lặp cụm 3 âm tiết |
| `d_fw_đó` | {"human": 0.4165, "sailor": 0.3285, "gemma": 0.1465, "d_sailor": -0.226, "d_gemma": -0.786, "ks_sailor": 0.0963, "ks_gemma": 0.3462} | từ "đó" |
| `d_fw_là` | {"human": 0.8124, "sailor": 0.3759, "gemma": 0.6791, "d_sailor": -0.7617, "d_gemma": -0.2279, "ks_sailor": 0.3122, "ks_gemma": 0.0951} | từ "là" |
| `d_fw_có` | {"human": 1.0035, "sailor": 0.4977, "gemma": 0.7289, "d_sailor": -0.7443, "d_gemma": -0.3814, "ks_sailor": 0.3429, "ks_gemma": 0.1702} | từ "có" |
| `d_fw_sự` | {"human": 0.2946, "sailor": 0.5357, "gemma": 0.6967, "d_sailor": 0.5196, "d_gemma": 0.6971, "ks_sailor": 0.2946, "ks_gemma": 0.289} | từ "sự" |
| `d_rep_4gram` | {"human": 0.0438, "sailor": 0.0436, "gemma": 0.0928, "d_sailor": -0.0024, "d_gemma": 0.6836, "ks_sailor": 0.0438, "ks_gemma": 0.3945} | lặp cụm 4 âm tiết |
| `d_fw_và` | {"human": 1.2931, "sailor": 1.2592, "gemma": 1.8139, "d_sailor": -0.0398, "d_gemma": 0.6261, "ks_sailor": 0.0641, "ks_gemma": 0.2672} | từ "và" |
| `d_zlib_ratio` | {"human": 0.5121, "sailor": 0.5374, "gemma": 0.4844, "d_sailor": 0.5662, "d_gemma": -0.5973, "ks_sailor": 0.317, "ks_gemma": 0.332} | tỉ lệ nén (cao = ít lặp) |
| `d_fw_một` | {"human": 0.593, "sailor": 0.3441, "gemma": 0.9774, "d_sailor": -0.4327, "d_gemma": 0.5697, "ks_sailor": 0.2079, "ks_gemma": 0.2339} | từ "một" |
| `d_p_colon` | {"human": 0.2334, "sailor": 0.6035, "gemma": 0.4612, "d_sailor": 0.5414, "d_gemma": 0.2925, "ks_sailor": 0.3432, "ks_gemma": 0.1638} | dấu ':' |

### 3. Từ loại (POS)

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `N` | {"Người": 0.2701, "Sailor2-8B": 0.2755, "Gemma-3-12B": 0.2716} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `Np` | {"Người": 0.0654, "Sailor2-8B": 0.058, "Gemma-3-12B": 0.0725} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `V` | {"Người": 0.2171, "Sailor2-8B": 0.2178, "Gemma-3-12B": 0.2186} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `A` | {"Người": 0.0515, "Sailor2-8B": 0.0597, "Gemma-3-12B": 0.0579} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `P` | {"Người": 0.0228, "Sailor2-8B": 0.0237, "Gemma-3-12B": 0.0159} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `R` | {"Người": 0.0472, "Sailor2-8B": 0.0391, "Gemma-3-12B": 0.0436} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `E` | {"Người": 0.0753, "Sailor2-8B": 0.0811, "Gemma-3-12B": 0.0807} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `C` | {"Người": 0.0335, "Sailor2-8B": 0.0335, "Gemma-3-12B": 0.0347} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `M` | {"Người": 0.0358, "Sailor2-8B": 0.0298, "Gemma-3-12B": 0.0334} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `CH` | {"Người": 0.1355, "Sailor2-8B": 0.1378, "Gemma-3-12B": 0.1273} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |
| `words_per_syll` | {"Người": 0.8765, "Sailor2-8B": 0.8226, "Gemma-3-12B": 0.8187} | tỉ lệ trung bình, 400 văn bản mỗi nhóm |

### 4. Hồ sơ văn phong

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `n_common_ai_features` | 7 | cùng chiều ở cả hai mô hình, |d| >= 0.3 |
| `n_flipped_features` | 6 | đổi chiều giữa hai mô hình, |d| >= 0.3 |
| `common_ai_features` | ["fw_có", "fw_sự", "n_sent_per100", "fw_quan_trọng", "fw_không", "fw_đặc_biệt", "fw_rất"] |  |
| `flipped_features` | ["mtld", "hapax", "ttr", "rep_2gram", "zlib_ratio", "fw_một"] |  |
| `ngrams_ai_both_models` | ["sự", "trọng", "việc", "quan trọng", "đáng", "nghiêm", "nghiêm trọng", "đáng kể", "trong việc", "quan", "năng", "mạnh", "đặc biệt", "đối mặt", "cộng đồng", "đặc biệt là", "biệt là", "mạnh mẽ", "mẽ", "2023"] | log-odds |z| > 3 ở cả hai |
| `ngrams_human_vs_both` | ["đó", "ở", "có", "không", "2", "thì", "nhưng", "nói", "vì", "hay", "3", "lần", "1", "khi", "cũng", "4", "rất", "đi", "vậy", "là"] | log-odds |z| > 3 ở cả hai |
| `ngrams_sailor_only` | ["của họ", "đối với", "bằng cách", "họ", "nó", "hoặc", "rằng", "anh ta", "theo đó", "ngoài ra", "chẳng hạn như", "hạn như", "duy", "hạnh", "hy vọng"] |  |
| `ngrams_gemma_only` | ["một", "những", "và", "là một", "hà nội", "đang", "cho thấy", "này được", "hà", "ra những", "nội", "người dân", "công bố", "đã", "và những"] |  |
