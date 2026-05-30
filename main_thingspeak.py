import os
import time
import shutil
import cv2
import requests  # Thư viện để gửi data lên web
from ultralytics import YOLO

# ================= CẤU HÌNH HỆ THỐNG =================
INPUT_DIR = "C:/Users/ngthe/OneDrive/AV/Desktop/DAMH 2/DETECT HUMAN ACTION/CODE/EDGE_FOG_CLOUD AI/input_images"       # Thư mục Pi gửi ảnh vào
PROCESSED_DIR = "C:/Users/ngthe/OneDrive/AV/Desktop/DAMH 2/DETECT HUMAN ACTION/CODE/EDGE_FOG_CLOUD AI/processed_images" # Thư mục chứa ảnh gốc đã xử lý (để backup)
OUTPUT_DIR = "C:/Users/ngthe/OneDrive/AV/Desktop/DAMH 2/DETECT HUMAN ACTION/CODE/EDGE_FOG_CLOUD AI/output_images"     # Thư mục chứa ảnh kết quả YOLO

# Cấu hình ThingSpeak
THINGSPEAK_API_KEY = "87JPCZY0VXGHYGX8" # Thay API Key của bạn vào đây
THINGSPEAK_URL = "https://api.thingspeak.com/update"

# Tạo các thư mục nếu chưa tồn tại
for folder in [INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    os.makedirs(folder, exist_ok=True)

print("[INFO] Đang tải model YOLOv8...")
model = YOLO("best.pt") 
print("[INFO] Model đã sẵn sàng!")

# ================= HÀM GỬI DỮ LIỆU LÊN THINGSPEAK =================
def send_to_thingspeak(data_value):
    try:
        params = {
            "api_key": THINGSPEAK_API_KEY,
            "field1": data_value  # Gửi tên hoặc số lượng vào Field 1
        }
        response = requests.get(THINGSPEAK_URL, params=params)
        if response.status_code == 200:
            print(f"[SUCCESS] Đã gửi '{data_value}' lên ThingSpeak.")
        else:
            print(f"[ERROR] Lỗi HTTP: {response.status_code}")
    except Exception as e:
        print(f"[ERROR] Không thể kết nối ThingSpeak: {e}")

# ================= HÀM XỬ LÝ CHÍNH =================
def process_images():
    print(f"[INFO] Đang theo dõi thư mục: {INPUT_DIR}...")
    
    while True:
        files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not files:
            time.sleep(0.1)
            continue
            
        files.sort(key=lambda x: os.path.getmtime(os.path.join(INPUT_DIR, x)))
        current_file = files[0]
        input_path = os.path.join(INPUT_DIR, current_file)
        
        img = cv2.imread(input_path)
        if img is None:
            time.sleep(0.1)
            continue
            
        print(f"\n[+] Đang xử lý: {current_file}")
        results = model.predict(source=img, conf=0.5, verbose=False) 
        
        # 5. Trích xuất tên Object
        detected_objects = []
        for r in results:
            for box in r.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                detected_objects.append(class_name)
        
        # --- GỬI DỮ LIỆU ---
        if detected_objects:
            # Gửi tên vật thể đầu tiên tìm thấy (ví dụ: 'person')
            # Hoặc bạn có thể gửi chuỗi: ", ".join(set(detected_objects))
            main_object = detected_objects[0] 
            print(f"    -> Phát hiện: {main_object}")
            send_to_thingspeak(main_object)
        else:
            print("    -> Không phát hiện vật thể.")
            send_to_thingspeak("None")
        # -------------------

        # 6. Lưu kết quả
        annotated_img = results[0].plot() 
        output_path = os.path.join(OUTPUT_DIR, f"detected_{current_file}")
        cv2.imwrite(output_path, annotated_img)
        
        cv2.imshow("YOLOv8 Realtime Detection", annotated_img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
        # 7. Dọn dẹp
        try:
            processed_path = os.path.join(PROCESSED_DIR, current_file)
            shutil.move(input_path, processed_path)
        except Exception as e:
            print(f"[ERROR] Lỗi khi di chuyển file: {e}")
        
        # Lưu ý: ThingSpeak bản miễn phí giới hạn 15s/lần gửi.
        # Nếu ảnh được đẩy vào quá nhanh, bạn nên thêm sleep ở đây.
        # time.sleep(15) 

if __name__ == "__main__":
    try:
        process_images()
    except KeyboardInterrupt:
        print("\n[INFO] Đã dừng.")
    finally:
        cv2.destroyAllWindows()