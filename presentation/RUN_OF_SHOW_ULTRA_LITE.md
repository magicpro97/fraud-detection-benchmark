# Run of Show — Ultra Lite (15 phút)

Mỗi dòng = 1 slide. Chỉ nhắc mục tiêu nói và một câu khóa để bám nhịp.

1) Tiêu đề — Thiết lập kỳ vọng: Benchmark gian lận, cân bằng Hiệu quả vs Giải thích.
2) Bối cảnh — Tổn thất lớn, cần hệ thống phát hiện tự động; đặt vấn đề trade-off.
3) Câu hỏi nghiên cứu — So sánh GBDT, EBM, TabNet: ai tốt hơn, có minh bạch không?
4) Ba hướng mô hình — GBDT (mạnh), EBM/LR (minh bạch), TabNet (DL cho tabular).
5) Dữ liệu & phương pháp — IEEE-CIS 200K; chia thời gian 60/20/20; drift hiện hữu.
6) Thước đo — PR-AUC chính, ROC-AUC phụ; bootstrap 1,000 lần, α=0.05.
7) Vì sao PR-AUC? — Tránh bị ROC-AUC đánh lừa khi dữ liệu lệch; tập trung bắt gian lận.
8) Cảnh báo — So sánh điểm đơn lẻ dễ sai; 0.2400 vs 0.2359 chưa nói lên gì.
9) Phân tích đúng — CI chồng lấn + McNemar/DeLong → khác biệt không đáng kể.
10) Kết quả chính — LGBM dẫn đầu PR-AUC; GBDT thống trị; TabNet kém kỳ vọng.
11) Kiểm định ý nghĩa — McNemar/DeLong: GBDT ≫ TabNet; TabNet ≈ LR.
12) PR Curves — Đường GBDT cao hơn; TabNet/LR gần trùng → xác nhận tương đương.
13) Tầm quan trọng đặc trưng — Top features nhất quán: card*, TransactionAmt, địa lý.
14) SHAP — Giải thích toàn cục + cục bộ; hỗ trợ kiểm toán và tuân thủ.
15) Vì sao TabNet thất bại — Dữ liệu chưa đủ lớn, nhạy tham số, ít lợi thế xử lý đặc trưng.
16) Khuyến nghị vận hành — Tự động: LGBM+SHAP; Rà soát tay: EBM; mô hình lai.
17) Đóng góp — Benchmark toàn diện, kiểm định chặt, hướng dẫn triển khai, tái lập.
18) Kết luận — Quy mô vừa/tabular: chọn GBDT; EBM khả thi khi cần minh bạch.
19) Hướng mở — Tuning sâu, mở rộng dữ liệu, cost-sensitive, fairness, online learning.
20) Q&A — Nhấn mạnh: PR-AUC, chia theo thời gian, giải thích được là bắt buộc.

Ghi chú nhanh:
- Số cần nhớ: PR-AUC LGBM ≈ 0.2359; tỷ lệ gian lận test ≈ 4.15%; 1,000 bootstrap.
- Câu chốt: “Đúng bài toán tabular: GBDT thắng; EBM giữ minh bạch; DL chưa vượt trội.”
