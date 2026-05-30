import os
import time
import shutil
import cv2
import firebase_admin
from firebase_admin import credentials, db
from ultralytics import YOLO

# ================= CẤU HÌNH HỆ THỐNG =================
INPUT_DIR = "C:/Users/ngthe/OneDrive/AV/Desktop/DAMH 2/DETECT HUMAN ACTION/CODE/EDGE_FOG_CLOUD AI/input_images"       # Thư mục Pi gửi ảnh vào
PROCESSED_DIR = "C:/Users/ngthe/OneDrive/AV/Desktop/DAMH 2/DETECT HUMAN ACTION/CODE/EDGE_FOG_CLOUD AI/processed_images" # Thư mục chứa ảnh gốc đã xử lý (để backup)
OUTPUT_DIR = "C:/Users/ngthe/OneDrive/AV/Desktop/DAMH 2/DETECT HUMAN ACTION/CODE/EDGE_FOG_CLOUD AI/output_images"     # Thư mục chứa ảnh kết quả YOLO

# ================= CẤU HÌNH FIREBASE =================
# Tải file JSON từ Firebase Console (Project Settings -> Service Accounts -> Generate New Private Key)
# Đặt file này trong thư mục project
FIREBASE_CREDENTIALS = "detect-fd91c-firebase-adminsdk-fbsvc-4e02581e2d.json"  # Đường dẫn đến file JSON của bạn
FIREBASE_DB_URL = "https://detect-fd91c-default-rtdb.asia-southeast1.firebasedatabase.app/"  # Thay URL Firebase của bạn

# Khởi tạo Firebase
if not firebase_admin._apps:
    cred = credentials.Certificate(FIREBASE_CREDENTIALS)
    firebase_admin.initialize_app(cred, {
        'databaseURL': FIREBASE_DB_URL
    })

# Tạo các thư mục nếu chưa tồn tại
for folder in [INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    os.makedirs(folder, exist_ok=True)

print("[INFO] Đang tải model YOLOv8...")
model = YOLO("best.pt") 
print("[INFO] Model đã sẵn sàng!")

# ================= HÀM GỬI DỮ LIỆU LÊN FIREBASE =================
def send_to_firebase(data):
    """
    Gửi dữ liệu lên Firebase Realtime Database
    data: dict hoặc giá trị đơn
    """
    try:
        # Tham chiếu đến node 'detections' trong database
        ref = db.reference('detections')
        
        # Tạo timestamp để theo dõi thời gian
        timestamp = int(time.time() * 1000)  # milliseconds
        
        # Tạo cấu trúc dữ liệu
        detection_data = {
            'timestamp': timestamp,
            'datetime': time.strftime('%Y-%m-%d %H:%M:%S'),
            'objects': data
        }
        
        # Gửi dữ liệu (tạo node mới với key tự động)
        new_ref = ref.push(detection_data)
        
        # Hoặc nếu muốn ghi đè lên node cố định:
        # ref.set(detection_data)
        
        print(f"[SUCCESS] Đã gửi dữ liệu lên Firebase. Key: {new_ref.key}")
        return True
        
    except Exception as e:
        print(f"[ERROR] Không thể gửi lên Firebase: {e}")
        return False

def update_current_detection(data):
    """
    Cập nhật detection hiện tại (ghi đè lên node 'current')
    """
    try:
        ref = db.reference('current_detection')
        detection_data = {
            'timestamp': int(time.time() * 1000),
            'datetime': time.strftime('%Y-%m-%d %H:%M:%S'),
            'objects': data
        }
        ref.set(detection_data)
        print(f"[SUCCESS] Đã cập nhật current_detection trên Firebase")
        return True
    except Exception as e:
        print(f"[ERROR] Không thể cập nhật current_detection: {e}")
        return False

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
        
        # Trích xuất tên Object
        detected_objects = []
        for r in results:
            for box in r.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                detected_objects.append(class_name)
        
        # --- GỬI DỮ LIỆU LÊN FIREBASE ---
        if detected_objects:
            # Đếm số lượng từng loại object
            object_counts = {}
            for obj in detected_objects:
                object_counts[obj] = object_counts.get(obj, 0) + 1
            
            # Chuẩn bị dữ liệu để gửi
            data_to_send = {
                'main_object': detected_objects[0],  # Vật thể đầu tiên
                'all_objects': detected_objects,      # Danh sách tất cả
                'counts': object_counts,              # Số lượng từng loại
                'total_count': len(detected_objects)  # Tổng số vật thể
            }
            
            print(f"    -> Phát hiện: {detected_objects}")
            print(f"    -> Thống kê: {object_counts}")
            
            # Gửi lên Firebase (ghi log lịch sử)
            send_to_firebase(data_to_send)
            
            # Cập nhật current detection
            update_current_detection(data_to_send)
            
        else:
            print("    -> Không phát hiện vật thể.")
            data_to_send = {
                'main_object': 'None',
                'all_objects': [],
                'counts': {},
                'total_count': 0
            }
            send_to_firebase(data_to_send)
            update_current_detection(data_to_send)
        # ---------------------------------

        # Lưu kết quả
        annotated_img = results[0].plot() 
        output_path = os.path.join(OUTPUT_DIR, f"detected_{current_file}")
        cv2.imwrite(output_path, annotated_img)
        
        cv2.imshow("YOLOv8 Realtime Detection", annotated_img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
        # Dọn dẹp
        try:
            processed_path = os.path.join(PROCESSED_DIR, current_file)
            shutil.move(input_path, processed_path)
        except Exception as e:
            print(f"[ERROR] Lỗi khi di chuyển file: {e}")
        
        # Firebase không có giới hạn gửi như ThingSpeak
        # Bạn có thể thêm delay nếu cần
        # time.sleep(0.5) 

if __name__ == "__main__":
    try:
        process_images()
    except KeyboardInterrupt:
        print("\n[INFO] Đã dừng.")
    finally:
        cv2.destroyAllWindows()