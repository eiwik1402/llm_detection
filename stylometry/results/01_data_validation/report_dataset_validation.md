
### 0. Cấu hình

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `REPO` | trieunh/vietnamese.human.ai.news.sets |  |
| `SEED` | 42 |  |
| `NEAR_DUP_NGRAM` | 5 |  |
| `NEAR_DUP_THR` | 0.8 |  |
| `NEAR_DUP_WITHIN_TRAIN` | True |  |
| `DROP_NEAR_DUP` | True |  |
| `COUNT_GEN_TOKENS` | True |  |
| `GEN_TOKENIZER` | {"train": "sail/Sailor2-8B-Chat", "validation": "sail/Sailor2-8B-Chat", "test": "google/gemma-3-12b-it"} |  |
| `TRUNC_MARGIN` | 5 |  |
| `LOOP_SENT_REPEAT` | 3 |  |
| `LOOP_REP8` | 0.2 |  |
| `NONVI_EN_RATIO` | 0.08 |  |
| `DROP_DEGENERATE` | False |  |
| `N_TRAIN_PAIRS` | None |  |
| `N_VAL_PAIRS` | 5000 |  |
| `MAX_TOKENS` | 300 |  |
| `MIN_TOKENS` | 80 |  |
| `CUT_AT_SENT` | True |  |
| `MAX_LEN_GAP` | 0.15 |  |
| `SHORTCUT_AUC` | 0.6 |  |

### 0. Môi trường

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `python` | 3.13.18 |  |
| `numpy` | 2.1.3 |  |
| `pandas` | 2.3.3 |  |
| `scikit-learn` | 1.6.1 |  |

### 1. Dữ liệu gốc

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `rows_train` | 41345 |  |
| `generator_train` | ["sail/Sailor2-8B-Chat"] |  |
| `gen_meta_train` | {"max_new_tokens": [512, 640, 768, 1024], "do_sample": [false], "num_beams": [1]} | giá trị khác nhau trong split |
| `rows_validation` | 19129 |  |
| `generator_validation` | ["sail/Sailor2-8B-Chat"] |  |
| `gen_meta_validation` | {"max_new_tokens": [512, 640, 768, 1024], "do_sample": [false], "num_beams": [1]} | giá trị khác nhau trong split |
| `rows_test` | 7222 |  |
| `generator_test` | ["google/gemma-3-12b-it"] |  |
| `gen_meta_test` | {"max_new_tokens": [512, 640, 768, 1024], "do_sample": [false], "num_beams": [1]} | giá trị khác nhau trong split |

### 1.1 Trùng chính xác

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `train∩validation` | {"text": 239, "prompt": 1090} | số text / prompt trùng |
| `train∩test` | {"text": 60, "prompt": 29} | số text / prompt trùng |
| `validation∩test` | {"text": 40, "prompt": 21} | số text / prompt trùng |
| `duplicated_text_in_train` | 261 |  |
| `rows_after_exact_filter` | {"train": 41084, "validation": 17965, "test": 7140} |  |
| `prompt_is_prefix_of_text` | {"train": 0.9999, "validation": 0.9998, "test": 1.0} | tỉ lệ; cặp không thỏa bị loại khi tạo cặp |

### 1.2 Trùng gần đúng

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `train~train` | {"n": 1198, "rate": 0.0292} | cosine >= 0.8 |
| `validation~train` | {"n": 456, "rate": 0.0254} | cosine >= 0.8 |
| `test~train` | {"n": 427, "rate": 0.0598} | cosine >= 0.8 |
| `test~validation` | {"n": 229, "rate": 0.0321} | cosine >= 0.8 |
| `dropped` | {"train": 1198, "validation": 456, "test": 625} |  |
| `rows_after` | {"train": 39886, "validation": 17509, "test": 6515} |  |

### 2.1 Đường tắt (dữ liệu thô)

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `chars_only_in_ai_top10` | [["'*'", 260184], ["'\\n'", 100701], ["'/'", 9239], ["'#'", 5344], ["'_'", 3883], ["'\\t'", 3241], ["'%'", 2834], ["'&'", 746], ["'@'", 622], ["'+'", 591]] | 5000 bài train |
| `auroc_n_chars` | {"Sailor (train)": 0.7915, "Gemma (test)": 0.7341} | AUROC đơn biến |
| `auroc_n_newline` | {"Sailor (train)": 0.9932, "Gemma (test)": 0.9998} | AUROC đơn biến |
| `auroc_n_asterisk` | {"Sailor (train)": 0.878, "Gemma (test)": 0.9987} | AUROC đơn biến |
| `auroc_n_slash_pct` | {"Sailor (train)": 0.775, "Gemma (test)": 0.6828} | AUROC đơn biến |
| `auroc_ends_with_punct` | {"Sailor (train)": 0.702, "Gemma (test)": 0.6607} | AUROC đơn biến |
| `auroc_starts_upper` | {"Sailor (train)": 0.5017, "Gemma (test)": 0.5038} | AUROC đơn biến |
| `lr_surface_acc_Sailor (val)` | 0.9927 | LR 6 đặc trưng bề mặt, 3000 cặp mỗi split |
| `lr_surface_acc_Gemma (test)` | 0.9997 | LR 6 đặc trưng bề mặt, 3000 cặp mỗi split |

### 2.2 Cắt cụt (max_new_tokens)

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `train` | {"n": 39886, "max_new_tokens_dist": {"512": 9652, "640": 10129, "768": 10147, "1024": 9958}, "ai_not_end_punct": 0.9175, "human_not_end_punct": 0.5616, "ai_chars_p50": 2409.0, "tokenizer": "sail/Sailor2-8B-Chat", "tok_p50": 766.0, "at_limit": 0.9997, "at_limit_and_not_end_punct": 0.9172} | at_limit = tỉ lệ chạm giới hạn (tokenizer); *_not_end_punct = không kết thúc bằng dấu câu |
| `validation` | {"n": 17509, "max_new_tokens_dist": {"512": 4158, "640": 4447, "768": 4305, "1024": 4599}, "ai_not_end_punct": 0.916, "human_not_end_punct": 0.5594, "ai_chars_p50": 2417.0, "tokenizer": "sail/Sailor2-8B-Chat", "tok_p50": 766.0, "at_limit": 0.9994, "at_limit_and_not_end_punct": 0.9155} | at_limit = tỉ lệ chạm giới hạn (tokenizer); *_not_end_punct = không kết thúc bằng dấu câu |
| `test` | {"n": 6515, "max_new_tokens_dist": {"512": 2156, "640": 2162, "768": 1710, "1024": 487}, "ai_not_end_punct": 0.8563, "human_not_end_punct": 0.5489, "ai_chars_p50": 2317.0, "tokenizer": "lỗi OSError"} | at_limit = tỉ lệ chạm giới hạn (tokenizer); *_not_end_punct = không kết thúc bằng dấu câu |
| `train_mnt512` | {"n": 9652.0, "ai_not_end_punct": 0.9525, "ai_chars_p50": 1795.0, "tok_p50": 512.0, "at_limit": 0.9999} |  |
| `train_mnt640` | {"n": 10129.0, "ai_not_end_punct": 0.9367, "ai_chars_p50": 2235.0, "tok_p50": 640.0, "at_limit": 0.9999} |  |
| `train_mnt768` | {"n": 10147.0, "ai_not_end_punct": 0.919, "ai_chars_p50": 2679.0, "tok_p50": 768.0, "at_limit": 0.9997} |  |
| `train_mnt1024` | {"n": 9958.0, "ai_not_end_punct": 0.8625, "ai_chars_p50": 3543.0, "tok_p50": 1024.0, "at_limit": 0.9993} |  |
| `validation_mnt512` | {"n": 4158.0, "ai_not_end_punct": 0.9557, "ai_chars_p50": 1793.0, "tok_p50": 512.0, "at_limit": 1.0} |  |
| `validation_mnt640` | {"n": 4447.0, "ai_not_end_punct": 0.9343, "ai_chars_p50": 2244.0, "tok_p50": 640.0, "at_limit": 1.0} |  |
| `validation_mnt768` | {"n": 4305.0, "ai_not_end_punct": 0.9136, "ai_chars_p50": 2673.0, "tok_p50": 768.0, "at_limit": 1.0} |  |
| `validation_mnt1024` | {"n": 4599.0, "ai_not_end_punct": 0.8648, "ai_chars_p50": 3539.0, "tok_p50": 1024.0, "at_limit": 0.9978} |  |
| `test_mnt512` | {"n": 2156.0, "ai_not_end_punct": 0.9499, "ai_chars_p50": 1849.0} |  |
| `test_mnt640` | {"n": 2162.0, "ai_not_end_punct": 0.9061, "ai_chars_p50": 2329.0} |  |
| `test_mnt768` | {"n": 1710.0, "ai_not_end_punct": 0.7865, "ai_chars_p50": 2762.0} |  |
| `test_mnt1024` | {"n": 487.0, "ai_not_end_punct": 0.4661, "ai_chars_p50": 3406.0} |  |

### 2.3 Đầu ra hỏng

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `train_ai` | {"loop_sent": 0.0068, "loop_rep8": 0.0788, "refusal": 0.0, "cjk": 0.0008, "english": 0.0012, "empty": 0.0, "any": 0.0829, "n": 39886} | tỉ lệ |
| `train_human` | {"loop_sent": 0.0026, "loop_rep8": 0.0086, "refusal": 0.0, "cjk": 0.0, "english": 0.0002, "empty": 0.0013, "any": 0.011, "n": 39886} | tỉ lệ |
| `validation_ai` | {"loop_sent": 0.0072, "loop_rep8": 0.0814, "refusal": 0.0, "cjk": 0.0011, "english": 0.0011, "empty": 0.0, "any": 0.0852, "n": 17509} | tỉ lệ |
| `validation_human` | {"loop_sent": 0.0033, "loop_rep8": 0.0099, "refusal": 0.0, "cjk": 0.0, "english": 0.0002, "empty": 0.0013, "any": 0.0125, "n": 17509} | tỉ lệ |
| `test_ai` | {"loop_sent": 0.0005, "loop_rep8": 0.0155, "refusal": 0.0, "cjk": 0.0014, "english": 0.0006, "empty": 0.0002, "any": 0.018, "n": 6515} | tỉ lệ |
| `test_human` | {"loop_sent": 0.002, "loop_rep8": 0.0074, "refusal": 0.0, "cjk": 0.0, "english": 0.0005, "empty": 0.0017, "any": 0.0106, "n": 6515} | tỉ lệ |
| `dropped` | {"train": 0, "validation": 0, "test": 0} |  |

### 3.1 Tạo cặp

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `charset_size` | 236 | ký tự xuất hiện >= 5 lần trong văn bản người train |
| `stats_tr` | {"input": 39886, "meta_lines_ai": 44751, "removed_chars_ai": 117722, "texts_with_removed_chars_ai": 25209, "trimmed_start_human": 29386, "trimmed_start_ai": 29620, "kept": 38337, "skip_no_sentence_cut": 1543, "removed_chars_human": 217, "texts_with_removed_chars_human": 80, "skip_prompt_not_prefix": 6, "mean_abs_len_gap": 11.49} | input / bị loại / giữ lại / số dòng meta và ký tự bị xóa |
| `stats_va` | {"input": 5000, "meta_lines_ai": 5646, "removed_chars_ai": 15514, "texts_with_removed_chars_ai": 3197, "trimmed_start_human": 3726, "trimmed_start_ai": 3765, "kept": 4831, "skip_no_sentence_cut": 168, "removed_chars_human": 21, "texts_with_removed_chars_human": 16, "meta_lines_human": 1, "skip_prompt_not_prefix": 1, "mean_abs_len_gap": 11.5} | input / bị loại / giữ lại / số dòng meta và ký tự bị xóa |
| `stats_te` | {"input": 6515, "meta_lines_ai": 8839, "removed_chars_ai": 14354, "texts_with_removed_chars_ai": 5018, "trimmed_start_human": 4684, "trimmed_start_ai": 4657, "kept": 6332, "removed_chars_human": 30, "texts_with_removed_chars_human": 17, "skip_no_sentence_cut": 183, "mean_abs_len_gap": 11.37} | input / bị loại / giữ lại / số dòng meta và ký tự bị xóa |
| `text_tr_human` | {"n_syll_mean": 257.0388, "n_syll_min": 80.0, "n_syll_max": 300.0, "ends_punct": 0.9999, "starts_upper": 0.8792} | số âm tiết, tỉ lệ kết thúc bằng dấu câu, bắt đầu chữ hoa |
| `text_tr_ai` | {"n_syll_mean": 258.4606, "n_syll_min": 80.0, "n_syll_max": 300.0, "ends_punct": 0.9999, "starts_upper": 0.9041} | số âm tiết, tỉ lệ kết thúc bằng dấu câu, bắt đầu chữ hoa |
| `text_va_human` | {"n_syll_mean": 256.8932, "n_syll_min": 82.0, "n_syll_max": 300.0, "ends_punct": 1.0, "starts_upper": 0.8857} | số âm tiết, tỉ lệ kết thúc bằng dấu câu, bắt đầu chữ hoa |
| `text_va_ai` | {"n_syll_mean": 258.4438, "n_syll_min": 81.0, "n_syll_max": 300.0, "ends_punct": 0.9998, "starts_upper": 0.9145} | số âm tiết, tỉ lệ kết thúc bằng dấu câu, bắt đầu chữ hoa |
| `text_te_human` | {"n_syll_mean": 258.0114, "n_syll_min": 80.0, "n_syll_max": 300.0, "ends_punct": 1.0, "starts_upper": 0.8702} | số âm tiết, tỉ lệ kết thúc bằng dấu câu, bắt đầu chữ hoa |
| `text_te_ai` | {"n_syll_mean": 259.9033, "n_syll_min": 80.0, "n_syll_max": 300.0, "ends_punct": 0.9998, "starts_upper": 0.9} | số âm tiết, tỉ lệ kết thúc bằng dấu câu, bắt đầu chữ hoa |

### 3.2 Ký tự bị lọc

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `human_summary` | {"total": 268, "distinct": 134, "cjk": 0, "emoji": 0, "texts_with_removed": 113, "texts_rate": 0.0022} |  |
| `human_top10` | [["'α'", 8], ["'Ụ'", 6], ["'ß'", 6], ["'Ü'", 6], ["'ń'", 5], ["'ʻ'", 5], ["'ī'", 5], ["'ᴠ'", 4], ["'�'", 4], ["'Ã'", 4]] |  |
| `ai_summary` | {"total": 147590, "distinct": 1338, "cjk": 4597, "emoji": 597, "texts_with_removed": 33424, "texts_rate": 0.6503} |  |
| `ai_top10` | [["'/'", 81542], ["'%'", 25640], ["'&'", 5851], ["'–'", 5649], ["'+'", 5328], ["'@'", 4889], ["'/'", 3614], ["'\\u200b'", 1646], ["'�'", 1423], ["'\\\\'", 1123]] |  |

### 3.3 Đường tắt (sau chuẩn hóa)

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `auroc_n_chars` | {"Sailor (train)": 0.5296, "Sailor (val)": 0.5288, "Gemma (test)": 0.5182} | AUROC đơn biến |
| `auroc_n_newline` | {"Sailor (train)": 0.5, "Sailor (val)": 0.5, "Gemma (test)": 0.5} | AUROC đơn biến |
| `auroc_n_asterisk` | {"Sailor (train)": 0.5, "Sailor (val)": 0.5, "Gemma (test)": 0.5} | AUROC đơn biến |
| `auroc_n_slash_pct` | {"Sailor (train)": 0.5, "Sailor (val)": 0.5, "Gemma (test)": 0.5} | AUROC đơn biến |
| `auroc_ends_with_punct` | {"Sailor (train)": 0.5, "Sailor (val)": 0.5, "Gemma (test)": 0.5006} | AUROC đơn biến |
| `auroc_starts_upper` | {"Sailor (train)": 0.5124, "Sailor (val)": 0.5144, "Gemma (test)": 0.5149} | AUROC đơn biến |
| `lr_surface_Sailor (val)` | {"acc": 0.5236, "auroc": 0.539} |  |
| `lr_surface_Gemma (test)` | {"acc": 0.5214, "auroc": 0.53} |  |
| `max_univariate_auroc` | 0.5296 | ngưỡng cảnh báo 0.6 |
| `features_over_threshold` | [] |  |

### 4. Kết quả cuối

| Tham số / kết quả | Giá trị | Ghi chú |
|---|---|---|
| `n_pairs` | {"tr": 38337, "va": 4831, "te": 6332} | số cặp (người, AI) sau kiểm định và chuẩn hóa |
