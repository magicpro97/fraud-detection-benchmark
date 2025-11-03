# Kịch bản trình bày — Benchmark Phát Hiện Gian Lận (15 phút)

Giữ gọn. Chỉ tay, ngắt nhịp, chuyển ý. Đọc nhanh các số ở cột bên phải.

| Trang | Tiêu đề | Mục tiêu (1 dòng) | Gợi ý | Số liệu điểm nhấn |
|------:|-------|---------------------|------|------------------|
| 1 | Tiêu đề | Đặt bối cảnh và mục tiêu | tạm dừng 1s | — |
| 2 | Vấn đề | Nêu mâu thuẫn (trade‑off) | chỉ: trade‑off | — |
| 3 | Câu hỏi nghiên cứu | Liệt kê 3 câu hỏi | chỉ: 1→2→3 | — |
| 4 | Khái niệm | Định nghĩa 3 họ mô hình | chỉ: GBDT→Interp→DL | — |
| 5 | Dữ liệu & Phương pháp | Nhấn mạnh chia theo thời gian & drift | chỉ: biểu đồ chia tập | N=200K; 27 đặc trưng; 60/20/20; 2.4%→4.15% |
| 6 | Chỉ số đánh giá | Biện minh PR‑AUC + độ nghiêm ngặt | chỉ: PR vs ROC; tạm dừng | 1,000 bootstrap; 95% CI; α=0.05 |
| 7 | Vì sao chọn chỉ số | Cho thấy ROC có thể gây hiểu nhầm | chỉ: bảng ví dụ | 1,000; 30; 20/30 vs 15/30; PR 0.65 vs 0.48 |
| 8 | Ý nghĩa thống kê | Cho thấy CI chồng lấp + p‑value | chỉ: CI; tạm dừng | A 0.2400 [0.205,0.275]; B 0.2359 [0.212,0.262]; p=0.127 |
| 9 | Kết quả chính | Xếp hạng đáng tin cậy | chỉ: dòng LGBM | LGBM 0.2359 [0.212,0.262]; XGB 0.2261; CATB 0.2011; EBM 0.1153; TabNet 0.1088; LR 0.0937 |
| 10 | Kiểm định | Xác nhận khác biệt | chỉ: McNemar, DeLong | 13/15; p<0.001; p=0.483; p=0.833 |
| 11 | Đường PR | Xác nhận trực quan | chỉ: đường xanh | baseline 4.15% |
| 12 | Tầm quan trọng | Nhấn mạnh đồng thuận | chỉ: card3, TransactionAmt | top: card3, TransactionAmt, card1 |
| 13 | SHAP | Giải thích toàn cục + cục bộ | chỉ: beeswarm; màu sắc | — |
| 14 | TabNet thất bại | 3 lý do trong bảng | chỉ: 3 cột | 200K vs ~1M+; n_d/n_a nhạy |
| 15 | Khuyến nghị vận hành | Chọn theo kịch bản | chỉ: các hàng; hybrid | LGBM 0.2359; EBM 0.1153; huấn luyện lại hàng tháng |
| 16 | Đóng góp | Tóm lược giá trị | tạm dừng | — |
| 17 | Kết luận | Kết thúc thông điệp | tạm dừng 2s | — |
| 18 | Hướng phát triển | Bước tiếp theo | — | 590K; tuning; chi phí; fairness; online |
| 19 | Hỏi & Đáp | Mời câu hỏi | mỉm cười | — |

Mẹo
- Giữ giao tiếp mắt với khán giả; chỉ dùng con trỏ khi trỏ vào con số.
- Mỗi slide nên có một lần ngắt nhịp (1–2s) sau ý chính.
- Thiếu thời gian: gộp nhanh Slides 6–8 trong khoảng 1 phút.
