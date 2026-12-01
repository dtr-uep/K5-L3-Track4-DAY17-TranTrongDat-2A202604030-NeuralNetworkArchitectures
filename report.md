# Báo cáo Day 17 — Neural Network Architectures

**Sinh viên:** Trần Trọng Đạt — **MSSV:** 2A202604030  
**Thiết lập:** MNIST, 55.000 ảnh train, 5.000 ảnh validation và 10.000 ảnh test; CPU, PyTorch 2.15.0+cpu. Mặc định train 2 epoch; các lượt 4 epoch được ghi riêng. Số liệu lấy từ `results.csv`; accuracy trong các bảng tính theo %. Chọn cấu hình bằng validation, dùng test để báo cáo kết quả cuối.

## 1. MLP và CNN gốc

Ở seed 0, MLP đạt validation **94,82%**, test **95,52%**, có **50.890** tham số và train trong **1,6 s**. CNN gốc đạt validation **98,18%**, test **98,48%**, có **9.098** tham số và train trong **13,5 s**. CNN chính xác hơn trên ảnh gốc dù ít tham số hơn khoảng **5,6 lần**, nhưng tốn thời gian tính toán hơn. MLP duỗi ảnh thành vector; CNN khai thác quan hệ không gian cục bộ và dùng chung kernel tại mọi vị trí. Vì vậy, một bộ trọng số có thể phát hiện cùng một kiểu nét ở nhiều vùng ảnh mà không cần học bộ trọng số riêng cho từng vị trí.

## 2. Thử nghiệm xáo pixel

| Model, seed 0 | Val gốc | Val xáo | Test gốc | Test xáo |
|---|---:|---:|---:|---:|
| MLP | 94,82 | 95,28 | 95,52 | 95,86 |
| CNN | 98,18 | 94,56 | 98,48 | 94,92 |

Cùng một hoán vị được dùng cho train, val và test. MLP gần như giữ được kết quả vì vẫn nhận đủ thông tin đầu vào; mức tăng nhỏ ở một seed chưa đủ để kết luận xáo pixel có lợi. CNN giảm **3,62 điểm phần trăm** trên val vì các pixel lân cận sau xáo không còn biểu diễn các nét cục bộ như ảnh gốc. Kết quả cho thấy lợi thế của CNN phụ thuộc vào cấu trúc không gian của dữ liệu.

## 3. Thử nghiệm cải tiến và chọn cấu hình

Các thay đổi riêng lẻ dưới đây đều chạy ở seed 0 và so với CNN gốc cùng seed. `Val shift4` đo ảnh validation dịch phải 4 pixel; p95 đo suy luận một ảnh trên CPU.

| Cấu hình | Val | Val shift4 | Tham số | Train (s) | p95 (ms) |
|---|---:|---:|---:|---:|---:|
| CNN gốc `w8-flatten` | 98,18 | 61,40 | 9.098 | 13,5 | 0,500 |
| CNN `w8-flatten-aug2` | 98,02 | **90,94** | 9.098 | 13,3 | 0,164 |
| CNN + BatchNorm | 98,16 | 64,16 | 9.146 | 14,7 | 0,226 |
| CNN + GAP | 66,14 | 64,86 | 1.418 | 13,5 | 0,226 |
| CNN width 16 | 98,66 | 68,60 | 20.490 | 35,6 | 1,096 |
| CNN dropout 0,2 | 98,16 | 61,66 | 9.098 | 18,8 | 0,659 |
| CNN 4 epoch | **98,68** | 61,98 | 9.098 | 34,6 | 0,397 |
| LSTM gốc | 96,98 | 49,82 | 24.714 | 5,9 | 0,226 |
| CNN + attention | 97,82 | 86,80 | 15.306 | 28,9 | 1,047 |
| Mamba `default` | 96,26 | 39,96 | 18.474 | 209,6 | 5,869 |

Mamba đọc ảnh thành chuỗi 28 hàng và dùng selective scan để cập nhật trạng thái. Ở seed 0, model đạt test accuracy **96,84%**, test shift2 **86,89%** và test shift4 **41,39%**. So với CNN gốc cùng seed, val accuracy thấp hơn **1,92 điểm phần trăm**, val shift4 thấp hơn **21,44 điểm phần trăm**, thời gian train dài hơn khoảng **15,5 lần**. Trong triển khai hiện tại trên CPU, vòng lặp scan theo thời gian có chi phí lớn; kết quả này không cho thấy lợi thế so với CNN cho bài toán MNIST với ngân sách 2 epoch. Mamba chỉ được đo ở một seed nên chưa đánh giá được độ biến động giữa các seed.

Ngưỡng giữ cấu hình là **98,18 − 0,50 = 97,68%** val accuracy. Chọn **CNN `w8-flatten-aug2`** (`--model cnn --augment 2`): val chỉ giảm **0,16 điểm phần trăm**, còn val shift4 tăng **29,54 điểm phần trăm**, cao nhất trong các cấu hình đạt ngưỡng đã thử. Augmentation dịch riêng từng ảnh train theo hai chiều trong khoảng ±2 pixel, tô phần lộ ra bằng màu nền sau chuẩn hóa; val và test giữ nguyên khi đánh giá ảnh gốc.

Tăng width hoặc số epoch cải thiện accuracy ảnh gốc nhưng cải thiện khả năng chịu dịch ít hơn augmentation. GAP giảm mạnh số tham số nhưng mất thông tin vị trí, cho kết quả thấp trong thiết lập 2 epoch này. CNN + attention đạt ngưỡng và chịu dịch tốt, nhưng vẫn thấp hơn cấu hình chọn, đồng thời nhiều tham số và chậm hơn. Các lượt bổ sung RNN, GRU, ViT, row Transformer và Mamba gốc đều dưới ngưỡng val; LSTM + augmentation đạt val **96,58%**, val shift4 **81,90%**, cũng chưa đạt ngưỡng. Đây là kết quả với ngân sách train đã dùng, chưa phải kết luận tổng quát về chất lượng từng kiến trúc. Thời gian và latency đo ở các lượt khác nhau có thể chịu ảnh hưởng của tải máy.

## 4. Kết quả ba seed và hạn chế

Hai cấu hình CNN được đối chiếu trên cùng các seed **0, 1, 2**. Bảng ghi **trung bình ± độ lệch chuẩn mẫu**; độ lệch chuẩn accuracy tính theo điểm phần trăm.

| Chỉ số | CNN gốc | CNN augmentation ±2 px |
|---|---:|---:|
| Val accuracy (%) | 98,09 ± 0,12 | 97,91 ± 0,10 |
| Val shift4 (%) | 60,33 ± 1,40 | 90,11 ± 0,74 |
| Test accuracy (%) | 98,47 ± 0,11 | 98,50 ± 0,08 |
| Test shift2 (%) | 95,29 ± 0,66 | 97,73 ± 0,09 |
| Test shift4 (%) | 62,82 ± 1,45 | 91,05 ± 0,60 |
| Train (s) | 13,17 ± 0,29 | 15,87 ± 2,55 |
| p95 (ms) | 0,355 ± 0,135 | 0,415 ± 0,290 |

Cấu hình chọn giữ nguyên **9.098 tham số**, tăng test shift4 trung bình **28,22 điểm phần trăm**, trong khi test accuracy ảnh gốc gần như tương đương; chênh lệch **0,03 điểm phần trăm** nhỏ hơn độ biến động giữa các seed. Augmentation chỉ áp dụng lúc train nên không thêm bước xử lý khi suy luận. Rủi ro còn lại là dữ liệu thực có thể bị xoay, đổi kích thước, nhiễu hoặc cắt mất nét; dịch ngẫu nhiên ±2 pixel chưa kiểm chứng khả năng xử lý các trường hợp đó. Các phép đo shift trong bài chỉ đánh giá dịch ngang sang phải, không đại diện đầy đủ cho mọi biến đổi thực tế.

## 5. Bonus: sinh ảnh bằng diffusion

Theo `diffusion.csv`, mạng diffusion có **349.633 tham số**, train **3 epoch** trên **55.000 ảnh**, seed **0**, với lịch nhiễu **T = 200**. Thời gian train là **504,4 s** trên CPU. Cùng mạng đã train được lấy mẫu bằng `ddim_eta1`, mỗi lượt sinh **64 ảnh**:

| Số lần gọi mạng | Thời gian sinh 64 ảnh (s) | Thời gian mỗi lần gọi (ms) | Tăng tốc so với 200 bước |
|---|---:|---:|---:|
| 200 | 9,87 | 49,4 | 1,00× |
| 20 | 0,99 | 49,4 | 9,97× |
| 5 | 0,27 | 54,7 | 36,56× |

| 200 bước | 20 bước | 5 bước |
|---|---|---|
| ![Ảnh diffusion 200 bước](samples_200.png) | ![Ảnh diffusion 20 bước](samples_20.png) | ![Ảnh diffusion 5 bước](samples_5.png) |

Quan sát ảnh mẫu: ở **200 bước**, nhiều ảnh có nét liền và hình dạng giống chữ số, nhưng vẫn có mẫu méo hoặc khó đọc. Ở **20 bước**, nhiều chữ số vẫn nhận ra được, dù một số nét biến dạng. Ở **5 bước**, các nét thường đứt, nhiều hạt nhiễu và khó nhận dạng hơn. Đây là nhận xét định tính trên các lưới ảnh, chưa có chỉ số định lượng chất lượng sinh ảnh hoặc đánh giá thống kê qua nhiều seed.

Giảm số bước làm thời gian sinh giảm gần theo số lần gọi mạng; chi phí mỗi lần gọi vẫn xấp xỉ **49–55 ms**. Trong lần đo này, **20 bước** là phương án cân bằng hợp lý giữa tốc độ và hình dạng chữ số quan sát được; **5 bước** nhanh nhất nhưng suy giảm chất lượng rõ hơn. Các test attention, `q_sample`, `diffusion_loss` và hai test selective scan của Mamba đã PASS; việc qua unit test xác nhận các phép toán được kiểm tra, không bảo đảm mọi ảnh sinh ra đều là chữ số hợp lệ.
