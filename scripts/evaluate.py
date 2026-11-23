"""Đánh giá metric, phân tích lỗi và tổng hợp so sánh.
Scaffold only; the experiment pipeline is not implemented yet.
"""
import argparse

# # So sánh và ablation
#
# Script khởi đầu; chưa có phân tích hoặc kết quả.
# - [ ] Dùng cùng folds và scoring giữa các phương pháp.
# - [ ] Báo cáo relevance/coverage/total, từng fold/seed và variability.
# - [ ] So sánh representation/model/ranking bằng ablation có giả thuyết.
# TODO: đọc config/dữ liệu, triển khai phân tích và ghi evidence.
# # Phân tích lỗi và chốt kết quả
#
# Script khởi đầu; chưa có phân tích hoặc kết quả.
# - [ ] Xem ranking failures, ví dụ lỗi điển hình, bias và leakage.
# - [ ] Đánh giá leaderboard overfitting, uncertainty, giới hạn generalization.
# - [ ] Chọn cấu hình bằng local evidence; chuyển pipeline final sang code tái lập.
# TODO: đọc config/dữ liệu, triển khai phân tích và ghi evidence.

def main():
    parser = argparse.ArgumentParser(description='Starter entry point: evaluate (not implemented yet).')
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--run-id', required=True)
    parser.parse_args()
    parser.exit(2, 'evaluate is not implemented yet; this is a starter entry point.\n')


if __name__ == '__main__':
    main()
