# Báo cáo: Kiểm định dataset và văn phong người / AI (stylometry)

Dataset: [`trieunh/vietnamese.human.ai.news.sets`](https://huggingface.co/datasets/trieunh/vietnamese.human.ai.news.sets) (tin tức tiếng Việt, người viết so với AI viết tiếp từ cùng một đoạn mở đầu).
Notebook: [`../../notebooks/corpus/data_validation.ipynb`](../../notebooks/corpus/data_validation.ipynb) → [`../../notebooks/stylometry/style_profile.ipynb`](../../notebooks/stylometry/style_profile.ipynb), chạy trên Kaggle (CPU).
Phạm vi: **chỉ kiểm định dữ liệu và mô tả văn phong**, chưa xây dựng bộ phát hiện.

---

## Tóm tắt

1. **Dữ liệu thô không dùng được để so sánh văn phong.** Chỉ với 6 đặc trưng định dạng (độ dài, xuống dòng, dấu `*`, ký tự `/ %`, dấu câu cuối, chữ hoa đầu), một Logistic Regression đã phân biệt người và AI với accuracy **99,3% (Sailor2)** và **99,97% (Gemma)**. Văn bản người đã bị crawler bỏ xuống dòng, markdown và một số ký tự, còn văn bản AI vẫn giữ nguyên.
2. **Có rò rỉ và trùng lặp giữa các split.** 1.090 prompt và 239 văn bản trùng chính xác giữa train và validation. Ngoài ra **6,0% bài test trùng gần đúng với train** (cosine ≥ 0,8). Toàn bộ các bài này đã bị loại.
3. **Gần như toàn bộ văn bản Sailor2 bị cắt cụt vì chạm `max_new_tokens`** (99,9% chạm giới hạn). Giới hạn này lại thay đổi ngẫu nhiên theo từng dòng (512–1024 token), nên độ dài văn bản AI phản ánh ngân sách sinh chứ không phản ánh mô hình. Gemma dừng tự nhiên thường hơn.
4. **Khoảng 8% văn bản Sailor2 có đoạn lặp** (lặp n-gram hoặc lặp câu), so với khoảng 1% phía người và 1,6% Gemma. Lời từ chối của trợ lý không xuất hiện. Chữ Hán/Hàn và đoạn tiếng Anh dưới 0,15%.
5. **Sau chuẩn hóa, không còn đường tắt định dạng.** AUROC đơn biến lớn nhất là 0,53 và LR trên đặc trưng bề mặt chỉ đạt khoảng 52%. Kết quả là **49.500 cặp** người/AI (38.337 train, 4.831 validation, 6.332 test), hai phía dài gần bằng nhau (chênh trung bình khoảng 11,5 âm tiết trên khoảng 258).
6. **Văn phong AI có một số dấu hiệu chung**: nhiều "sự", "quan trọng", "đặc biệt", "nghiêm trọng", "đáng kể", "cộng đồng"; ít "có", "không", "rất", "thì", "nhưng"; câu dài hơn. Tuy vậy **36% đặc trưng đổi chiều giữa Sailor2 và Gemma**, nổi bật nhất là độ đa dạng từ vựng: Sailor2 đa dạng hơn người, Gemma kém đa dạng hơn người.
7. **Kết luận:** dataset dùng được cho nghiên cứu văn phong **sau khi chuẩn hóa theo pipeline ở mục 2**. Có ba lưu ý quan trọng: train và test do hai mô hình sinh có văn phong khác nhau; văn bản Sailor2 bị cắt theo ngân sách token; dữ liệu còn một phần đầu ra bị lặp.

---

## 1. Dữ liệu và thiết lập

### 1.1 Dataset gốc

| Split | Số dòng | Mô hình sinh | Giải mã | `max_new_tokens` |
|---|---:|---|---|---|
| train | 41.345 | `sail/Sailor2-8B-Chat` | greedy (`do_sample=False`, `num_beams=1`) | 512 / 640 / 768 / 1024 (thay đổi theo dòng) |
| validation | 19.129 | `sail/Sailor2-8B-Chat` | greedy | 512 / 640 / 768 / 1024 |
| test | 7.222 | `google/gemma-3-12b-it` | greedy | 512 / 640 / 768 / 1024 |
| **Tổng** | **67.696** | | | |

Mỗi dòng gồm `text` (bài báo đầy đủ của người), `user_prompt` (đoạn mở đầu, là tiền tố của `text` ở 99,98–100% số dòng) và văn bản AI viết tiếp từ `user_prompt`.

### 1.2 Quy trình

```
67.696 dòng ─► 1.1 lọc trùng chính xác ─► 1.2 lọc trùng gần đúng ─► 2.x kiểm tra dữ liệu thô (chỉ báo cáo)
           ─► 3 chuẩn hóa + tạo cặp (cắt theo câu, cùng độ dài) ─► 49.500 cặp ─► phân tích văn phong
```

### 1.3 Tham số chính

| Nhóm | Tham số | Giá trị |
|---|---|---|
| Trùng gần đúng | shingle / ngưỡng cosine / loại bỏ | 5 âm tiết / 0,80 / có (giữ bản xuất hiện trước) |
| Cắt cụt | tokenizer / biên `TRUNC_MARGIN` | Sailor2 (Gemma là repo gated nên không tải được) / 5 token |
| Đầu ra hỏng | câu lặp / tỉ lệ 8-gram lặp / tiếng Anh | ≥ 3 lần / ≥ 0,20 / ≥ 8% từ chức năng tiếng Anh |
| Đầu ra hỏng | `DROP_DEGENERATE` | `False` (chỉ báo cáo, không loại) |
| Tạo cặp | số cặp train / validation | toàn bộ / **lấy mẫu 5.000** |
| Tạo cặp | độ dài mỗi phía | 80–300 âm tiết, cắt ở ranh giới câu, chênh ≤ 15% |
| Đường tắt | ngưỡng cảnh báo AUROC đơn biến | 0,60 |
| Văn phong | ngưỡng Cohen's d | 0,2 / 0,5 / 0,8 (nhỏ / vừa / lớn) |
| Văn phong | log-odds n-gram | 1–3 âm tiết, `min_df = 20`, \|z\| > 3 ở cả hai mô hình |
| Văn phong | POS (underthesea) | 400 văn bản mỗi nhóm |
| Chung | seed | 42 |
| Môi trường | Kaggle | Python 3.13.18, numpy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1 |

Toàn bộ tham số nằm trong [`../corpus/data_validation/report_dataset_validation.md`](../corpus/data_validation/report_dataset_validation.md) và [`style_profile/report_style_profile.md`](style_profile/report_style_profile.md).

---

## 2. Kiểm định dữ liệu

### 2.1 Rò rỉ và trùng lặp

**Trùng chính xác** (cùng `text` hoặc cùng `user_prompt`):

| | Trùng text | Trùng prompt |
|---|---:|---:|
| train ∩ validation | 239 | **1.090** |
| train ∩ test | 60 | 29 |
| validation ∩ test | 40 | 21 |
| trùng bên trong train | 261 | |

Các dòng validation/test trùng text hoặc prompt với train đã bị loại, cùng với các bài trùng bên trong train. Sau bước này còn **41.084 / 17.965 / 7.140** dòng. Số prompt trùng nhiều hơn hẳn số text trùng (1.090 so với 239): nhiều bài khác nhau có chung đoạn mở đầu, ví dụ tin thời tiết hoặc thông cáo theo khuôn.

**Trùng gần đúng** (cosine giữa tập shingle 5 âm tiết ≥ 0,80):

| Truy vấn ~ tham chiếu | Số bài trùng | Tỉ lệ |
|---|---:|---:|
| train ~ train (bản sau trùng bản trước) | 1.198 | 2,9% |
| validation ~ train | 456 | 2,5% |
| **test ~ train** | **427** | **6,0%** |
| test ~ validation | 229 | 3,2% |

Đã loại 1.198 / 456 / 625 bài, còn **39.886 / 17.509 / 6.515** dòng. Các bài trùng gần đúng thường là: cùng một bài đăng lại trên báo khác, bản tin thời tiết theo khuôn, bản cập nhật của cùng một tin, hoặc khối chữ cố định ở chân trang (ví dụ "Trang Thông tin điện tử Docbao.vn ... Giấy phép thiết lập...").

### 2.2 Đường tắt định dạng trên dữ liệu thô

Một số ký tự chỉ xuất hiện ở phía AI, vì crawler đã bỏ chúng khỏi phía người. Đếm trên 5.000 bài train:

| Ký tự | `*` | `\n` | `/` | `#` | `_` | `\t` | `%` | `&` | `@` | `+` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Số lần | 260.184 | 100.701 | 9.239 | 5.344 | 3.883 | 3.241 | 2.834 | 746 | 622 | 591 |

AUROC đơn biến của từng đặc trưng bề mặt (0,5 = không phân biệt; mẫu 3.000 cặp mỗi split):

| Đặc trưng | Sailor2 (train) | Gemma (test) |
|---|---:|---:|
| số lần xuống dòng | **0,993** | **1,000** |
| số dấu `*` (markdown) | 0,878 | **0,999** |
| số ký tự (độ dài) | 0,792 | 0,734 |
| số ký tự `/ %` | 0,775 | 0,683 |
| kết thúc bằng dấu câu | 0,702 | 0,661 |
| bắt đầu bằng chữ hoa | 0,502 | 0,504 |

LR trên 6 đặc trưng này đạt accuracy **0,9927 (Sailor2 validation)** và **0,9997 (Gemma test)**. Nói cách khác, dữ liệu thô có đường tắt gần như tuyệt đối, và mọi so sánh văn phong phải làm trên dữ liệu đã chuẩn hóa.

### 2.3 Văn bản AI bị cắt cụt vì `max_new_tokens`

| Split | `max_new_tokens` | Số dòng | AI không kết thúc bằng dấu câu | Độ dài AI trung vị (ký tự) | Chạm giới hạn (tokenizer) |
|---|---:|---:|---:|---:|---:|
| train | 512 | 9.652 | 95,3% | 1.795 | 99,99% |
| | 640 | 10.129 | 93,7% | 2.235 | 99,99% |
| | 768 | 10.147 | 91,9% | 2.679 | 99,97% |
| | 1024 | 9.958 | 86,3% | 3.543 | 99,93% |
| validation | 512–1024 | 17.509 | 91,6% | 2.417 | 99,94% |
| test (Gemma) | 512 | 2.156 | 95,0% | 1.849 | không đo được (repo gated) |
| | 640 | 2.162 | 90,6% | 2.329 | – |
| | 768 | 1.710 | 78,7% | 2.762 | – |
| | 1024 | **487** | **46,6%** | 3.406 | – |

Phía người làm mốc: 55–56% văn bản người không kết thúc bằng dấu câu (thường kết thúc bằng tên tác giả hoặc tên nguồn).

Nhận xét:
- **Sailor2 gần như không bao giờ tự dừng**: 99,9% văn bản chạm đúng giới hạn token, kể cả ở mức 1024. Độ dài văn bản AI tăng tuyến tính theo giới hạn (khoảng 1.800 lên khoảng 3.540 ký tự), tức độ dài do ngân sách sinh quyết định.
- **Gemma dừng tự nhiên thường hơn**: ở mức 1024, chỉ 47% văn bản Gemma kết thúc dở dang.
- **Phân bố giới hạn ở test lệch so với train**: mức 1024 chiếm 7,5% ở test, so với khoảng 25% ở train và validation.
- Pipeline chuẩn hóa xử lý được vấn đề này: mỗi phía chỉ giữ tối đa 300 âm tiết đầu và luôn cắt ở cuối một câu hoàn chỉnh, nên đoạn bị cắt ngang không vào dữ liệu phân tích.

### 2.4 Đầu ra hỏng

Tỉ lệ văn bản bị gắn cờ, đo trên văn bản trước chuẩn hóa; phía người dùng làm mốc:

| Split | Phía | Câu lặp ≥ 3 lần | 8-gram lặp ≥ 20% | Từ chối | Chữ Hán/Hàn | Tiếng Anh | Rỗng | **Bất kỳ** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| train | AI (Sailor2) | 0,68% | 7,88% | 0 | 0,08% | 0,12% | 0 | **8,29%** |
| | người | 0,26% | 0,86% | 0 | 0 | 0,02% | 0,13% | 1,10% |
| validation | AI (Sailor2) | 0,72% | 8,14% | 0 | 0,11% | 0,11% | 0 | **8,52%** |
| | người | 0,33% | 0,99% | 0 | 0 | 0,02% | 0,13% | 1,25% |
| test | AI (Gemma) | 0,05% | 1,55% | 0 | 0,14% | 0,06% | 0,02% | **1,80%** |
| | người | 0,20% | 0,74% | 0 | 0 | 0,05% | 0,17% | 1,06% |

Ví dụ: "Xổ số Quảng Trị." lặp 7 lần; danh sách "KQXSMB. XSMN. XSKT. Xổ số kiến thiết..." (tỉ lệ 8-gram lặp 0,86); câu cảnh báo dông lặp 4 lần; chèn chữ Hàn "(양동마을)" hoặc nguyên một tiêu đề tiếng Trung "[zh]中国超级联赛...".

Lặp đoạn là lỗi đặc trưng của Sailor2 khi sinh greedy và không dừng (gấp khoảng 8 lần phía người). Các văn bản này **vẫn được giữ** trong dữ liệu phân tích (`DROP_DEGENERATE = False`).

### 2.5 Chuẩn hóa và tạo cặp

Các bước:
1. Bỏ `user_prompt` khỏi phía người.
2. Bỏ dòng meta dạng lời trợ lý ("Dưới đây là ...:", "Nguồn:", "Tóm tắt:", đề mục ≤ 6 từ kết thúc bằng ":"...).
3. Bỏ markdown, rồi bỏ gạch đầu dòng và số thứ tự đầu dòng.
4. Chỉ giữ ký tự có trong văn bản người (bộ 236 ký tự); gộp khoảng trắng.
5. Nếu văn bản bắt đầu giữa câu thì bỏ mảnh câu đầu. Cắt cả hai phía **ở ranh giới câu** (tách câu có xử lý chữ viết tắt như `TP.`, `ThS.`, `PGS.TS`), dài 80–300 âm tiết, hai phía chênh ≤ 15%.

| | train | validation | test |
|---|---:|---:|---:|
| Đầu vào (dòng) | 39.886 | 5.000 (mẫu) | 6.515 |
| Bỏ mảnh câu đầu (người / AI) | 29.386 / 29.620 | 3.726 / 3.765 | 4.684 / 4.657 |
| Loại: không tìm được điểm cắt hợp lệ | 1.543 | 168 | 183 |
| Loại: prompt không phải tiền tố | 6 | 1 | 0 |
| **Cặp giữ lại** | **38.337 (96,1%)** | **4.831 (96,6%)** | **6.332 (97,2%)** |
| Chênh độ dài trung bình trong cặp (âm tiết) | 11,49 | 11,50 | 11,37 |
| Dòng meta bị xóa (AI / người) | 44.751 / 0 | 5.646 / 1 | 8.839 / 0 |

Sau chuẩn hóa: độ dài trung bình khoảng 257 âm tiết (người) và khoảng 259 âm tiết (AI); 100% văn bản kết thúc bằng dấu câu; 87–91% bắt đầu bằng chữ hoa ở cả hai phía.

### 2.6 Ký tự bị bộ lọc xóa

| Phía | Tổng ký tự bị xóa | Loại khác nhau | Chữ Hán/Hàn/Nhật | Emoji | Văn bản bị ảnh hưởng |
|---|---:|---:|---:|---:|---:|
| người | 268 | 134 | 0 | 0 | 113 (0,22%) |
| AI | 147.590 | 1.338 | 4.597 | 597 | **33.424 (65,0%)** |

Ký tự bị xóa nhiều nhất ở phía AI là `/` (81.542), `%` (25.640), `&`, `–`, `+`, `@`, ký tự rỗng `\u200b`.

Hệ quả quan trọng: crawler đã xóa `/`, `%`, `+` khỏi phía người **từ trước**, và để đối xứng, bộ lọc xóa luôn các ký tự này ở phía AI. Vì vậy ở **cả hai phía**, ngày tháng và tỉ số bị dính liền: "29/3/2023" thành "2932023", "31/7" thành "317", "45+4'" thành "454'". Các đặc trưng về chữ số vẫn so sánh công bằng được, nhưng nội dung số không còn đọc đúng.

### 2.7 Sau chuẩn hóa còn đường tắt không?

| Đặc trưng | Sailor2 (train) | Sailor2 (val) | Gemma (test) |
|---|---:|---:|---:|
| số ký tự | 0,530 | 0,529 | 0,518 |
| xuống dòng / `*` / `/ %` | 0,500 | 0,500 | 0,500 |
| kết thúc bằng dấu câu | 0,500 | 0,500 | 0,501 |
| bắt đầu bằng chữ hoa | 0,512 | 0,514 | 0,515 |

LR trên đặc trưng bề mặt: accuracy 0,524 (Sailor2 validation) và 0,521 (Gemma test), AUROC khoảng 0,53–0,54. **Không còn đường tắt định dạng nào** (ngưỡng cảnh báo 0,60).

---

## 3. Văn phong người và AI

Tính trên 49.500 cặp đã chuẩn hóa: Sailor2 so với người lấy từ train (38.337 cặp), Gemma so với người lấy từ test (6.332 cặp). Có 98 đặc trưng, gồm từ vựng, câu, dấu câu, độ lặp và 70 từ/cụm chức năng (tính trên 100 âm tiết).

### 3.1 Tổng quan

| | Sailor2 so với người | Gemma so với người |
|---|---:|---:|
| Số đặc trưng có \|d\| ≥ 0,2 (nhỏ) | 33 | 44 |
| \|d\| ≥ 0,5 (vừa) | 9 | 12 |
| \|d\| ≥ 0,8 (lớn) | 4 | 1 |

**36%** đặc trưng có \|d_Sailor2\| > 0,2 **đổi chiều** ở Gemma. Không có đặc trưng đơn lẻ nào tách người và AI thật rõ (phần lớn \|d\| < 0,8). Khác biệt văn phong là tổng của nhiều tín hiệu nhỏ.

![Effect size](style_profile/figures/effect_size_sailor_vs_gemma.png)

### 3.2 Đặc điểm chung của AI (cùng chiều ở cả hai mô hình, \|d\| ≥ 0,3)

| Đặc trưng (trên 100 âm tiết) | Người | Sailor2 | Gemma | d Sailor2 | d Gemma |
|---|---:|---:|---:|---:|---:|
| từ "sự" | 0,30 | 0,54 | 0,70 | +0,52 | +0,70 |
| "quan trọng" | 0,04 | 0,10 | 0,13 | +0,40 | +0,50 |
| "đặc biệt" | 0,06 | 0,13 | 0,14 | +0,35 | +0,38 |
| từ "có" | 1,00 | 0,50 | 0,73 | −0,74 | −0,38 |
| từ "không" | 0,62 | 0,37 | 0,43 | −0,46 | −0,33 |
| từ "rất" | 0,15 | 0,08 | 0,07 | −0,31 | −0,32 |
| số câu / 100 âm tiết | 3,52 | 3,19 | 3,04 | −0,33 | −0,51 |

Cụm từ đặc trưng (weighted log-odds, \|z\| > 3 ở cả hai mô hình):
- **AI:** sự, quan trọng, nghiêm trọng, đáng kể, trong việc, việc, mạnh mẽ, đặc biệt (là), đối mặt, cộng đồng.
- **Người:** đó, ở, có, không, thì, nhưng, nói, vì, hay, lần, khi, cũng, rất, đi, vậy, là, cùng các chữ số 1, 2, 3, 4.

Diễn giải: AI viết theo lối **danh từ hóa và nhấn mạnh trừu tượng** ("sự", "việc", "tầm quan trọng của việc", "đáng kể", "mạnh mẽ"), câu dài hơn (ít câu hơn trên 100 âm tiết). Người viết theo lối **tường thuật cụ thể và khẩu ngữ hơn**: nhiều từ nối như "thì", "nhưng", "vì", "hay", động từ "nói", "đi", nhiều số liệu và chi tiết cụ thể.

![Cụm từ đặc trưng](style_profile/figures/distinctive_ngrams.png)

### 3.3 Đặc điểm đổi chiều giữa hai mô hình (không phải dấu hiệu AI phổ quát)

| Đặc trưng | Người | Sailor2 | Gemma | d Sailor2 | d Gemma |
|---|---:|---:|---:|---:|---:|
| MTLD (đa dạng từ vựng) | 139,4 | 238,5 | 124,5 | **+1,55** | −0,34 |
| tỉ lệ hapax | 0,417 | 0,539 | 0,361 | +1,29 | −0,63 |
| TTR | 0,615 | 0,709 | 0,570 | +1,25 | −0,59 |
| lặp cụm 2 âm tiết | 0,207 | 0,165 | 0,296 | −0,42 | **+0,89** |
| tỉ lệ nén zlib (cao = ít lặp) | 0,512 | 0,537 | 0,484 | +0,57 | −0,60 |
| từ "một" | 0,59 | 0,34 | 0,98 | −0,43 | +0,57 |

Sailor2 dùng từ **đa dạng hơn** người. Gemma thì **lặp từ và cụm từ nhiều hơn** người: lặp cụm 3 âm tiết d = +0,80, lặp cụm 4 âm tiết d = +0,68. Vì vậy "độ đa dạng từ vựng" không phải dấu hiệu chung của văn AI, mà là đặc điểm riêng của từng mô hình.

![Phân phối đặc trưng](style_profile/figures/feature_distributions.png)

### 3.4 Đặc điểm riêng

- **Sailor2:** ít "được" (d = −0,41) và "cho biết" (−0,34); hay dùng đại từ và từ nối kiểu văn dịch: "của họ", "họ", "nó", "anh ta", "đối với", "bằng cách", "hoặc", "rằng", "theo đó", "ngoài ra", "chẳng hạn như"; nhiều dấu ":".
- **Gemma:** nhiều "và" (+0,63), "những" (+0,45), "đang" (+0,39), "đã" (+0,33); câu dài nhất dài hơn (+0,50), ít dấu "." (−0,45) và ";" (−0,34); hay dùng "là một", "cho thấy", "người dân", "công bố", "Hà Nội", "Việt Nam".

### 3.5 Từ loại (underthesea, 400 văn bản mỗi nhóm)

| Nhãn | Người | Sailor2 | Gemma |
|---|---:|---:|---:|
| N (danh từ) | 0,270 | 0,275 | 0,272 |
| Np (tên riêng) | 0,065 | 0,058 | 0,072 |
| V (động từ) | 0,217 | 0,218 | 0,219 |
| A (tính từ) | **0,051** | 0,060 | 0,058 |
| P (đại từ) | 0,023 | 0,024 | **0,016** |
| R (phó từ) | **0,047** | 0,039 | 0,044 |
| E (giới từ) | 0,075 | 0,081 | 0,081 |
| C (liên từ) | 0,034 | 0,033 | 0,035 |
| M (số từ) | **0,036** | 0,030 | 0,033 |
| CH (dấu câu) | 0,135 | 0,138 | 0,127 |
| từ / âm tiết | **0,877** | 0,823 | 0,819 |

Cả hai mô hình AI dùng **nhiều tính từ và giới từ hơn**, **ít phó từ và số từ hơn** người. Tỉ lệ từ trên âm tiết thấp hơn, tức AI dùng nhiều **từ ghép đa âm tiết** hơn. Riêng Gemma dùng ít đại từ hơn rõ rệt. Đây là mẫu nhỏ (400 văn bản), chỉ nên xem như chỉ báo bổ sung.

---

## 4. Kết luận về dữ liệu

1. **Dữ liệu thô không đạt yêu cầu** cho so sánh văn phong: tín hiệu định dạng (xuống dòng, markdown, ký tự bị crawler xóa) tách được người và AI gần như tuyệt đối.
2. **Sau pipeline chuẩn hóa, dữ liệu đạt yêu cầu.** Đường tắt định dạng bị loại (AUROC ≤ 0,53), hai phía cùng độ dài và cùng ranh giới câu, rò rỉ giữa các split đã được xử lý. Còn lại 49.500 cặp, đủ lớn cho phân tích thống kê.
3. **Văn bản AI là bản cắt theo ngân sách token, không phải bài viết hoàn chỉnh.** Sailor2 chạm giới hạn ở 99,9% số dòng, và giới hạn này được gán ngẫu nhiên (512–1024). Mọi phân tích về độ dài hay cấu trúc toàn bài trên dữ liệu thô đều bị nhiễu bởi yếu tố này.
4. **Dữ liệu còn chứa đầu ra lặp** (khoảng 8% Sailor2). Hiện các văn bản này vẫn được giữ; chúng có thể làm tăng các đặc trưng lặp của AI.
5. **Train và test khác nhau về mô hình sinh.** 36% đặc trưng đổi chiều; độ đa dạng từ vựng đảo ngược hoàn toàn. Test (Gemma) là một phân phối khác hẳn train (Sailor2), không phải một tập held-out cùng phân phối. Kết luận văn phong rút ra từ một mô hình không tự động đúng cho mô hình khác.
6. **Một số thông tin đã mất từ lúc crawl, không khôi phục được:** cấu trúc đoạn văn (không có xuống dòng ở phía người) và các ký tự `/ % +`, nên số liệu và ngày tháng bị dính liền.

---

## 5. Hạn chế và khuyến nghị

| Hạn chế | Ảnh hưởng | Khuyến nghị |
|---|---|---|
| Validation chỉ lấy mẫu 5.000 / 17.509 dòng | Số liệu validation có sai số lấy mẫu | Đặt `N_VAL_PAIRS = None` nếu cần dùng toàn bộ |
| Kiểm tra đường tắt thô dùng mẫu 3.000 cặp mỗi split | Không đáng kể (accuracy đã gần 100%) | Giữ nguyên |
| Tokenizer Gemma là repo gated | Tỉ lệ cắt cụt ở test chỉ đo gián tiếp | Thêm Hugging Face token có quyền truy cập Gemma rồi chạy lại mục 2.3 |
| Đầu ra lặp vẫn được giữ (`DROP_DEGENERATE = False`) | Có thể phóng đại đặc trưng lặp của AI | Chạy lại với `DROP_DEGENERATE = True` để kiểm tra độ nhạy |
| Ngưỡng trùng gần đúng 0,80 là heuristic | Có thể sót bài sửa nhiều, hoặc loại nhầm bài cùng khuôn | Xem thêm khoảng cosine 0,5–0,8 |
| Luật lọc dòng meta | Xóa nhầm 1 văn bản người ("Bài viết này ủng hộ việc ...") trên khoảng 51 nghìn | Không đáng kể |
| POS chỉ 400 văn bản mỗi nhóm | Ước lượng tỉ lệ từ loại còn nhiễu | Tăng `N_POS` nếu cần kết luận về từ loại |
| Chỉ 2 mô hình sinh, chỉ greedy decoding, một domain (tin tức) | Khó tổng quát các dấu hiệu "văn AI" | Bổ sung mô hình, cách sinh và domain khác |

---

## 6. Cấu trúc thư mục

```
results/
├── corpus/
│   └── data_validation/
│       ├── report_dataset_validation.md     bảng tham số + kết quả kiểm định (dán vào báo cáo)
│       ├── report_dataset_validation.csv    cùng nội dung, mở bằng Excel
│       └── dataset_config.json              cấu hình, thống kê tạo cặp, mẫu dòng meta bị xóa
└── stylometry/
    ├── report.md                            ← báo cáo này
    └── style_profile/
        ├── report_style_profile.md / .csv   bảng tham số + kết quả văn phong
        ├── style_profile.md                 tóm tắt văn phong tự sinh
        ├── style_profile.csv                hồ sơ văn phong từng đặc trưng (có diễn giải)
        ├── feature_stats.csv                trung bình, Cohen's d, KS của 98 đặc trưng
        ├── pos_profile.csv                  tỉ lệ từ loại
        ├── distinctive_ngrams.csv           z log-odds của toàn bộ ~259 nghìn n-gram
        └── figures/                         3 biểu đồ dùng trong báo cáo

stylometry/results/data/                                dữ liệu trung gian (đầu vào cho bước sau, có thể tạo lại)
├── pairs.parquet                    49.500 cặp đã chuẩn hóa (pair_id, label, text, prompt)
└── features.parquet                 98 đặc trưng của từng văn bản
```

**Tái lập:** chạy `../../notebooks/corpus/data_validation.ipynb` (Kaggle, CPU, *Internet: On*). Sau đó chạy `../../notebooks/stylometry/style_profile.ipynb` với output của notebook đầu làm input. Dữ liệu gốc không được lưu ở đây vì tải lại được từ Hugging Face.
