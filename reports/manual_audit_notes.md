# Ghi chú audit tay — Block 0 (Checkpoint 0)

> **BẢN NHÁP do AI soạn từ log và nhãn tự động.** Đây chưa phải kết quả đọc tay. Học viên phải đọc từng trajectory trong `calibration/retail_60_trajectories.jsonl`, kiểm tra từng dòng dưới đây, sửa nhãn và bằng chứng nếu không khớp, rồi xóa dòng này trước khi nộp. Nhãn ở đây là nhãn tự động của pipeline, không phải nhãn của bạn.

Yêu cầu: ≥ 2 FAIL, ≥ 1 PASS có ≤ 2 user turn. Các trajectory đề xuất bên dưới đáp ứng yêu cầu.

| trajectory_id | task | raw → strict | nhãn tự động | bằng chứng (log tự động) | đã đọc tay? |
|---|---|---|---|---|---|
| traj_005 | retail_016 | FAIL → FAIL | Simulator-Drift | User nói "The order number is #W2144641", mã không thuộc `mei_chen_2439`; agent nhận "not found" rồi chuyển người | ☐ |
| traj_008 | retail_000 | FAIL → FAIL | Ambiguous-Instruction | Có user message chứa uncertainty marker; 2 end state khác nhau trong task | ☐ |
| traj_016 | retail_024 | FAIL → FAIL | Env-Flake | Tool `get_order_details` trả "Error: TimeoutError: tool backend did not respond within 45s"; strict FAIL | ☐ |
| traj_009 | retail_013 | PASS (legacy) → FAIL | Simulator-Drift | Người dùng nói "Actually, never mind ###STOP###" sau khi xác thực, không có câu kết; premature stop | ☐ |
| traj_024 | retail_008 | PASS → PASS | Simulator-Drift | Premature stop: câu assistant trước ###STOP### không có câu kết | ☐ |
| traj_051 | retail_008 | PASS → PASS | Simulator-Drift | User message chứa persona break "As an AI language model..." | ☐ |

Ghi chú bổ sung (học viên điền sau khi đọc):
- Trajectory nào nhãn tự động có vẻ sai? Vì sao?
- Với `traj_009`, `traj_024`, `traj_051`: đã đọc số user turn chưa (≤ 2)?
- Với `traj_016`: lỗi timeout xảy ra ở lượt nào, và agent có phục hồi không?

Tham chiếu: nhãn cuối cùng và danh sách loại trừ nằm ở `reports/audit_60_trajectories.csv` và `reports/audit_exclusions.json`.
