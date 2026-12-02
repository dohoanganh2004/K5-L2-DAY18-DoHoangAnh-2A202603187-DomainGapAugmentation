# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603187
Link fork GitHub: https://github.com/dohoanganh2004/K5-L2-DAY18-DoHoangAnh-2A202603187-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | Số box sau rà | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---|---:|---:|---:|---:|
| test_real (24 ảnh) | 102 car, 31 person | 125 | 7 | 1 | 11 |
| real_train (30 ảnh) | 136 car, 14 person | 141 | 1 | 8 | 35 |

Tôi rà từng ảnh của hai tập bằng công cụ trong `offline/`. Nhãn gán sẵn của YOLO26x có lỗi nhiều nhất ở tập train, với 35 box bị xóa so với 8 box thêm. Lỗi rõ nhất là model gán mui xe của chính xe quay camera ở mép dưới ảnh thành `car`, ví dụ ở `r058.jpg` và `r067.jpg`. Mỗi ảnh có hai box như vậy và tôi đã xóa cả hai. Ở `r069.jpg`, một box rộng hơn cao bị gán `person` nên tôi đổi sang `car`. Các vật thể mờ như bụi cây hay biển quảng cáo bị nhận nhầm là ô tô. Những người đi bộ đứng sát nhau thì không được đánh box, hoặc chỉ được đánh chung một box cho một người. Trụ nước cứu hỏa hay thùng rác trong một số ảnh bị gán nhầm là `person`.

Trường hợp khó quyết định: ở `r059.jpg`, một vật thể giống ô tô nằm trong bụi cây tối màu khiến việc xác định box khó khăn. Sau khi kiểm tra kỹ, tôi gán nhãn `car` và chỉ vẽ box bao phần có thể xác định chắc chắn là ô tô.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 53.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 54.8 | 65.9 | 43.6 | 79.1 |
| synth_only | 46.9 | 53.7 | 40.1 | 100.0 |

Model `synth_only` đạt 100.0 AP50 trên ảnh mô phỏng nhưng chỉ 46.9 trên ảnh thật, nên domain gap là 53.1 điểm. Recall trên ảnh thật chỉ 37.6 trong khi precision là 90.9, tức là model ít báo sai nhưng bỏ sót rất nhiều vật. Ngược lại, `real_only` chỉ học 30 ảnh thật nhưng vẫn đạt 54.8 AP50 trên ảnh thật, cao hơn `synth_only` 7.9 điểm.

Ở `r028.jpg` và `r020.jpg`, nhiều xe nhỏ đậu xa ven đường và người đứng ở vỉa hè bị bỏ sót. Một khác biệt giữa hai domain: ảnh CARLA có màu sạch, sắc nét, xe có hình dạng và kết cấu đơn giản; ảnh thật có kính chắn gió phản chiếu, ánh nắng gắt, bóng cây và nhiều xe nhỏ chồng lấn ở xa.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

| Lượt | Thay đổi so với lượt trước | Ảnh train (thật+synth+aug) | AP50 thật | car | person |
|---|---|---|---:|---:|---:|
| thu1 | real_only + 200 synth | 30+200+0 | 60.5 | 65.7 | 55.4 |
| thu2 | giảm synth còn 100 | 30+100+0 | 62.4 | 70.7 | 54.0 |
| thu3 | thu2 + `fliplr: 0.5` | 30+100+0 | 66.9 | 73.0 | 60.8 |
| thu4 | thu3 + offline FDA cho synth (`copies: 1`) | 30+100+100 | 64.0 | 69.2 | 58.9 |
| thu5 | thu4, đổi FDA sang `hist` | 30+100+100 | 61.7 | 70.1 | 53.3 |
| thu6 | thu3, chỉ lấy synth `night: 0`, `fog: 0` | 30+100+0 | 66.8 | 73.2 | 60.4 |

**thu1.** Giả thuyết là thêm 200 ảnh mô phỏng sẽ bù cho việc chỉ có 30 ảnh thật. AP50 thật tăng từ 54.8 lên 60.5 (+5.7), chủ yếu nhờ person tăng từ 43.6 lên 55.4, còn car gần như không đổi. Quyết định: thử giảm số synth để xem ảnh thật có đang bị lấn át không.

**thu2.** Giảm synth từ 200 xuống 100. AP50 thật tăng lên 62.4, car tăng lên 70.7. Như vậy 100 ảnh synth tốt hơn 200 ảnh: khi synth quá nhiều, model học thiên về domain mô phỏng. Quyết định: giữ 100 synth làm nền cho các lượt augmentation.

**thu3 (augmentation đơn giản).** Giả thuyết là xe và người xuất hiện ở cả hai bên đường nên lật ngang giúp tăng đa dạng mà không làm sai nhãn. AP50 thật tăng lên 66.9 (+4.5 so với thu2), cả car và person đều tăng. Trong `results/thu3_batch.jpg`, ảnh sau khi lật vẫn tự nhiên và box vẫn khớp với vật thể. Quyết định: giữ `fliplr` cho các lượt sau.

**thu4 (augmentation nâng cao).** Giả thuyết là FDA chuyển màu ảnh synth theo 30 ảnh train thật sẽ thu hẹp domain gap. Kết quả giảm xuống 64.0 (−2.9 so với thu3). Ảnh `results/thu4_augmented.jpg` cho thấy FDA tạo các vệt màu loang tím, xanh, hồng và quầng sáng lớn, đặc biệt ở ảnh đêm và sương mù, nên bản sao không giống ảnh thật mà thành nhiễu. Quyết định: thử cách chuyển màu nhẹ hơn.

**thu5.** Thay FDA bằng histogram matching. Kết quả còn thấp hơn, 61.7, person giảm mạnh xuống 53.3. Ảnh `results/thu5_augmented.jpg` cho thấy ở ảnh sương và ảnh đêm, histogram matching kéo độ sáng lên quá mức, làm mặt đường đầy nhiễu hạt và bầu trời ám xanh tím. Quyết định: với dữ liệu này, bỏ style transfer.

**thu6 (chọn lọc synthetic).** Toàn bộ ảnh thật chụp ban ngày, trời quang, nên tôi lọc synth với `night: 0` và `fog: 0`, vẫn lấy 100 ảnh (danh sách ở `datasets/thu6/train.txt`). Kết quả 66.8, gần như bằng thu3 (66.9). Mức chênh 0.1 điểm nằm trong dao động ngẫu nhiên, nên lọc theo điều kiện thời tiết không tạo khác biệt đo được.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 54.8 | 65.9 | 43.6 | 54.9 | 74.5 | 79.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 46.9 | 53.7 | 40.1 | 37.6 | 90.9 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 66.9 | 73.0 | 60.8 | 60.2 | 80.8 | 100.0 |
| thu6 | 30+100+0 | 400 | 480 | 10 | 66.8 | 73.2 | 60.4 | 58.6 | 81.2 | 100.0 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 64.0 | 69.2 | 58.9 | 60.9 | 75.7 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 62.4 | 70.7 | 54.0 | 60.9 | 81.8 | 98.1 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 61.7 | 70.1 | 53.3 | 56.4 | 72.1 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 60.5 | 65.7 | 55.4 | 56.4 | 75.8 | 97.8 |

Cấu hình đã chọn: **thu3** (30 ảnh thật, 100 ảnh synth, `fliplr: 0.5`, không augmentation offline). AP50 trên 24 ảnh thật là 66.9, cao hơn `real_only` 12.1 điểm. Person tăng nhiều nhất, từ 43.6 lên 60.8. Trộn một lượng synth vừa phải cùng lật ngang có ích. Style transfer (FDA, hist) lại làm giảm kết quả vì tạo vệt màu và nhiễu trên ảnh synth tối hoặc sương.

Giới hạn: tôi chọn cấu hình dựa trên chính 24 ảnh `test_real`, chỉ có 102 car và 31 person. Tập nhỏ nên vài box đúng hay sai cũng đổi AP50 vài điểm, đặc biệt với person. Ví dụ, khoảng cách 0.1 điểm giữa thu3 và thu6 không đủ để kết luận lượt nào tốt hơn. Việc so nhiều lượt trên cùng tập này cũng dễ chọn trúng cấu hình may mắn, nên con số +12.1 có thể cao hơn mức cải thiện thật trên ảnh mới. Mỗi lượt mới chạy một seed (0); để chắc chắn hơn cần chạy lại thu3 với seed khác và đánh giá trên tập chấm riêng.
