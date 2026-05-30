import os
import time
import shutil
import cv2
from ultralytics import YOLO

# ================= CẤU HÌNH HỆ THỐNG =================
INPUT_DIR = "C:/Users/ngthe/Downloads/Test/ReceivedImages"       # Thư mục Pi gửi ảnh vào
PROCESSED_DIR = "C:/Users/ngthe/Downloads/Test/ProcessedImages" # Thư mục chứa ảnh gốc đã xử lý (để backup)
OUTPUT_DIR = "C:/Users/ngthe/Downloads/Test/output_images"     # Thư mục chứa ảnh kết quả YOLO

# Tạo các thư mục nếu chưa tồn tại
for folder in [INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    os.makedirs(folder, exist_ok=True)

# Khởi tạo model YOLOv8 (tự động tải file yolov8n.pt về nếu chưa có)
print("[INFO] Đang tải model YOLOv8...")
model = YOLO("best.pt") 
print("[INFO] Model đã sẵn sàng!")

# ================= HÀM XỬ LÝ CHÍNH =================
def process_images():
    print(f"[INFO] Đang theo dõi thư mục: {INPUT_DIR}...")
    
    while True:
        # 1. Lấy danh sách tất cả các file có trong thư mục input
        files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not files:
            # Nếu không có file nào, nghỉ 0.1s rồi quét lại (tối ưu CPU)
            time.sleep(0.1)
            continue
            
        # 2. Sắp xếp file theo thời gian tạo (xử lý file cũ nhất trước)
        files.sort(key=lambda x: os.path.getmtime(os.path.join(INPUT_DIR, x)))
        current_file = files[0]
        input_path = os.path.join(INPUT_DIR, current_file)
        
        # 3. Đọc ảnh và xử lý trường hợp "Ảnh chưa gửi xong"
        img = cv2.imread(input_path)
        if img is None:
            # File đang được Pi copy sang nên chưa hoàn thiện, chờ 100ms
            # print(f"[WARN] File {current_file} chưa sẵn sàng, đang chờ...")
            time.sleep(0.1)
            continue
            
        print(f"\n[+] Đang xử lý: {current_file}")
        
        # 4. Thực hiện Detect object bằng YOLOv8
        # verbose=False để ẩn các log rác của YOLO trên terminal
        results = model.predict(source=img, conf=0.5, verbose=False) 
        
        # 5. Trích xuất tên Object
        detected_objects = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                class_id = int(box.cls[0]) # Lấy ID của object
                class_name = model.names[class_id] # Lấy tên dựa trên ID
                detected_objects.append(class_name)
                
        # In ra màn hình (Sau này bạn có thể gom mảng này gửi lên ThingSpeak)
        print(f"    -> Object phát hiện được: {detected_objects}")
        
        # 6. Hiển thị và lưu kết quả
        # r.plot() sẽ tự động vẽ bounding box và label lên ảnh
        annotated_img = results[0].plot() 
        
        # Lưu ảnh đã detect
        output_path = os.path.join(OUTPUT_DIR, f"detected_{current_file}")
        cv2.imwrite(output_path, annotated_img)
        
        # Hiển thị ảnh realtime (Nhấn 'q' trên cửa sổ ảnh để tắt hoàn toàn)
        cv2.imshow("YOLOv8 Realtime Detection", annotated_img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Đã dừng chương trình.")
            break
            
        # 7. Dọn dẹp: Di chuyển ảnh gốc sang thư mục processed để không bị xử lý lặp lại
        try:
            processed_path = os.path.join(PROCESSED_DIR, current_file)
            shutil.move(input_path, processed_path)
        except Exception as e:
            print(f"[ERROR] Lỗi khi di chuyển file: {e}")

if __name__ == "__main__":
    try:
        process_images()
    except KeyboardInterrupt:
        print("\n[INFO] Đã ép dừng chương trình.")
    finally:
        cv2.destroyAllWindows()