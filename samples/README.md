# Ảnh mẫu

3 cặp ảnh lấy từ split **Test** của bộ LOL-v2 `Real_captured`, dùng để chạy thử
mà không cần tải toàn bộ dataset:

```
low/      3 ảnh thiếu sáng (đầu vào)
normal/   3 ảnh tham chiếu cùng cảnh (để so sánh)
```

Chạy thử:

```powershell
python predict.py --input samples/low --output out --post
```

Kết quả ghi vào `out/`, đặt cạnh ảnh trong `samples/normal/` để đối chiếu.

Ảnh thuộc bản quyền của nhóm công bố bộ dữ liệu LOL-v2; chỉ kèm ở đây cho mục
đích minh hoạ/demo. Repo không phân phối lại toàn bộ dataset.
