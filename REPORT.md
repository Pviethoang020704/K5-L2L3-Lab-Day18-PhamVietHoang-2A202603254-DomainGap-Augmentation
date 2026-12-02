# Báo cáo Day 18

Mã số: 2A202603254  
Link fork GitHub: https://github.com/Pviethoang020704/K5-L2L3-Lab-Day18-PhamVietHoang-2A202603254-DomainGap-Augmentation  
Nơi train và thiết bị: Google Colab, GPU NVIDIA Tesla T4 theo thông tin phiên train. Các JSON kết quả ghi `device: "0"` nhưng không lưu tên GPU để đối chiếu độc lập.

## 1. Dữ liệu và rà nhãn

Tập test có 108 car và 22 person; so với nhãn gán sẵn, tôi giữ nguyên 126 box, chỉnh 3, thêm 1 và xóa 14 box. Tập train có 137 car và 13 person; tôi giữ 146 box, chỉnh 1, thêm 3 và xóa 30 box. Lệnh `labels` đã xuất ảnh soát cho cả hai tập.

Khi rà ảnh test, tôi sửa box car ở r012 và r020; riêng r011 có một box person cần chỉnh, một người nhỏ bị bỏ sót được thêm và một box không khớp người thực tế bị xóa. Ở tập train, r058 có thêm ba box person nhìn thấy trong ảnh. Một lỗi gán nhãn nổi bật là box car rộng sát đáy ảnh, lặp lại ở nhiều ảnh, dù đó là phần xe gắn camera chứ không phải một xe mục tiêu riêng.

Trường hợp khó quyết định là r045: ảnh cho thấy một phần nắp capo xe gắn camera ở mép dưới, và XML gốc đặt box car lớn từ khoảng (171, 268) đến (427, 300) lên vùng này. Sau khi đối chiếu ảnh gốc và quy tắc nhãn, tôi xóa box đó thay vì tính phần capo là một xe cần phát hiện. Các tên ảnh và số box trên đây được đối chiếu trực tiếp với XML gốc, XML đã rà và ảnh minh chứng.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 62.4

Domain gap của baseline `synth_only` là 95.5 - 33.1 = 62.4 điểm AP50, tính bằng AP50 synth trừ AP50 thật. Trong `synth_only_misses.jpg`, ảnh r028 có xe thật được đánh dấu đỏ là bị bỏ sót; đối chiếu `synth_only_pred.json` với nhãn ground truth cũng cho thấy dự đoán tương ứng không đạt IoU 0.5. Tôi chỉ ghi nhận trường hợp bỏ sót này, không suy đoán nguyên nhân cụ thể.

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.1 | 60.6 | 31.7 | 79.2 |
| synth_only | 33.1 | 38.0 | 28.3 | 95.5 |

Ảnh thật trong tập kiểm tra chủ yếu là ảnh đường ban ngày, có bóng cây, phản sáng và nhiều xe ở xa; ảnh mô phỏng trong batch có cảnh CARLA với kết cấu dựng bằng máy tính, xe/người, cùng các điều kiện như đêm, mưa hoặc sương. Hai miền vì vậy khác nhau về bề mặt, ánh sáng và bối cảnh nhìn thấy trong ảnh. Số liệu cho thấy chênh lệch lớn giữa hai miền, nhưng riêng số liệu này chưa xác định được nguyên nhân của từng box bị bỏ sót.

## 3. Quá trình thử nghiệm

Cả bốn lượt dùng 30 ảnh thật, `iterations = 400`, `imgsz = 480`, `freeze = 10` và seed 0. `lab.py` chọn ảnh synthetic sau các điều kiện lọc cấu hình bằng cách sắp theo SHA-256 của chuỗi seed và mã ảnh, rồi lấy đủ `count` ảnh đầu; đây là lấy mẫu xác định theo seed. Các cấu hình không đặt điều kiện lọc, không có `synth_exclude.txt` và không chứng minh việc loại ảnh thủ công: thu1 dùng 200/448 ảnh, còn thu2–thu4 dùng 100/448 ảnh. `offline` để trống ở cả bốn lượt.

- **thu1:** Giả thuyết là thêm ảnh mô phỏng sẽ bổ sung biến thiên cảnh và cải thiện nhận diện ảnh thật. So với `real_only`, thay đổi là thêm 200 ảnh synthetic vào 30 ảnh thật, không augmentation bổ sung. AP50 thật đạt 55.5, tăng 9.4 điểm so với baseline thật. Kết quả cho thấy cấu hình trộn cải thiện trên tập này; lượt tiếp theo giảm số synthetic còn 100 để kiểm tra tỷ lệ dữ liệu.
- **thu2:** Giả thuyết là giảm synthetic có thể giữ lợi ích mà không để dữ liệu mô phỏng chiếm tỷ trọng quá lớn. So với thu1, giảm synthetic từ 200 xuống 100; phần còn lại giữ nguyên, tổng cộng 30 ảnh thật và 100 synthetic, không augmentation. AP50 thật đạt 56.5, tăng 1.0 điểm so với thu1 và là kết quả tốt nhất trong các lượt. Tôi giữ cấu hình này làm mốc, rồi thử thêm riêng lật ngang.
- **thu3:** Giả thuyết là lật ngang với `fliplr = 0.5` giúp mô hình bớt phụ thuộc hướng xuất hiện của xe/người. So với thu2, chỉ thêm lật ngang; số ảnh vẫn là 30 thật và 100 synthetic. AP50 thật đạt 55.3, giảm 1.2 điểm; AP50 person tăng từ 45.4 lên 46.4 nhưng AP50 car giảm từ 67.7 xuống 64.2. Tôi không giữ mức tăng riêng của person làm tiêu chí đủ để chọn cấu hình và chuyển sang thử mosaic.
- **thu4:** Giả thuyết là `mosaic = 0.5` kết hợp lật ngang có thể giúp nhận diện vật thể trong nhiều bố cục hơn. So với thu3, thêm mosaic 0.5 và giữ `fliplr = 0.5`; số ảnh vẫn là 30 thật và 100 synthetic. AP50 thật còn 52.4, giảm 2.9 điểm so với thu3. Kết quả không ủng hộ thêm mosaic trong cấu hình này, nên tôi quay lại thu2 thay vì kết hợp augmentation này.

Tôi đã xem các ảnh `batch.jpg` và `misses.jpg` của baseline cùng bốn lượt. Trong `thu3_batch.jpg`, các box nhìn chung vẫn bám những xe lớn dễ thấy; người nhỏ, vật bị che và các tile hiển thị thu nhỏ khó xác nhận chính xác chỉ bằng montage. `thu4_batch.jpg` cho thấy các mảnh cảnh mosaic và đối tượng bị cắt ở ranh giới ghép; box trên các vật thể nhìn rõ vẫn theo sát vật thể, nhưng việc định vị đối tượng nhỏ hoặc sát mép khó hơn. Các ảnh `misses.jpg` là kết quả trên ảnh kiểm tra thật và vẫn cho thấy vật thể bị bỏ sót, không phải ảnh để khẳng định mọi box huấn luyện sau biến đổi đều chính xác.

## 4. Kết quả và kết luận

Bảng dưới đây được chép nguyên từ `python scripts/lab.py compare`. Theo AP50 thật, thu2 đứng đầu với 56.5; cấu hình được chọn là 30 ảnh thật, 100 ảnh synthetic, không augmentation bổ sung, `iterations = 400`, `imgsz = 480`, `freeze = 10`. Thu2 có AP50 car 67.7, person 45.4, recall 56.9, precision 80.4 và AP50 synth 100.0. Mức tăng so với `real_only` là 56.5 - 46.1 = 10.4 điểm AP50.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.1 | 60.6 | 31.7 | 51.5 | 73.6 | 79.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.1 | 38.0 | 28.3 | 26.2 | 81.0 | 95.5 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 56.5 | 67.7 | 45.4 | 56.9 | 80.4 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 55.5 | 67.4 | 43.6 | 53.8 | 81.4 | 99.7 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.3 | 64.2 | 46.4 | 50.8 | 79.5 | 99.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 52.4 | 64.5 | 40.3 | 53.1 | 72.6 | 99.8 |

Việc thêm synthetic có thể giúp vì mô hình được tiếp xúc với nhiều xe, người và bối cảnh hơn so với chỉ 30 ảnh thật. Tuy nhiên, tăng từ 100 lên 200 ảnh synthetic không làm AP50 thật tăng thêm, và lật ngang hoặc mosaic trong hai lượt này cũng không cải thiện điểm tổng; các phép biến đổi có thể làm thay đổi phân bố dữ liệu theo cách không khớp hoàn toàn với ảnh thật. Tôi chỉ có một seed và cùng tập 24 ảnh thật được dùng nhiều lần để so, nên chênh lệch nhỏ chưa thể xem là có ý nghĩa thống kê; tập này cũng có thể chưa đại diện cho khả năng tổng quát hóa trên ảnh mới.
