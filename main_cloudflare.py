import os
import time
import shutil
import cv2
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
import firebase_admin
from firebase_admin import credentials, db
from ultralytics import YOLO

# ================= CẤU HÌNH HỆ THỐNG =================
INPUT_DIR = "C:/Users/ngthe/OneDrive/AV/Desktop/DAMH 2/DETECT HUMAN ACTION/CODE/EDGE_FOG_CLOUD AI/input_images"       # Thư mục Pi gửi ảnh vào
PROCESSED_DIR = "C:/Users/ngthe/OneDrive/AV/Desktop/DAMH 2/DETECT HUMAN ACTION/CODE/EDGE_FOG_CLOUD AI/processed_images" # Thư mục chứa ảnh gốc đã xử lý (để backup)
OUTPUT_DIR = "C:/Users/ngthe/OneDrive/AV/Desktop/DAMH 2/DETECT HUMAN ACTION/CODE/EDGE_FOG_CLOUD AI/output_images"     # Thư mục chứa ảnh kết quả YOLO

# ================= CẤU HÌNH CLOUDFLARE R2 =================
CLOUDFLARE_ACCOUNT_ID = "2ba86c61b4aeba7c5e5bddf933f6a7c3"
R2_ACCESS_KEY_ID = "953cf82f6eba0d9d1e8e84eb47497514"
R2_SECRET_ACCESS_KEY = "6255bc5308f0bf7d929fffe0f855ae7eb9eea8f5c9ecbe6516d7269d96f686fc"
R2_BUCKET_NAME = "detect"
R2_PUBLIC_URL = "https://pub-238b9f5e434d4357b6717bafc083529a.r2.dev"

# SỬA: Endpoint URL không bao gồm tên bucket
R2_ENDPOINT = f"https://{CLOUDFLARE_ACCOUNT_ID}.r2.cloudflarestorage.com"

# ================= CẤU HÌNH FIREBASE =================
FIREBASE_CREDENTIALS = "firebase-credentials.json"
FIREBASE_DB_URL = "https://phat-hien-default-rtdb.firebaseio.com/"

# Khởi tạo Firebase
if not firebase_admin._apps:
    if not os.path.exists(FIREBASE_CREDENTIALS):
        print(f"[ERROR] Không tìm thấy file {FIREBASE_CREDENTIALS}")
        exit(1)
    cred = credentials.Certificate(FIREBASE_CREDENTIALS)
    firebase_admin.initialize_app(cred, {
        'databaseURL': FIREBASE_DB_URL
    })

# Tạo các thư mục nếu chưa tồn tại
for folder in [INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    os.makedirs(folder, exist_ok=True)

# ================= KHỞI TẠO MODEL =================
print("[INFO] Đang tải model YOLOv8...")
try:
    if not os.path.exists("best.pt"):
        print("[ERROR] Không tìm thấy file best.pt!")
        print(f"       Thư mục hiện tại: {os.getcwd()}")
        exit(1)
    model = YOLO("best.pt")
    print("[INFO] Model đã sẵn sàng!")
except Exception as e:
    print(f"[ERROR] Không thể tải model: {e}")
    exit(1)

# ================= KHỞI TẠO R2 CLIENT =================
def init_r2_client():
    """Khởi tạo S3 client cho Cloudflare R2"""
    try:
        s3_client = boto3.client(
            's3',
            endpoint_url=R2_ENDPOINT,
            aws_access_key_id=R2_ACCESS_KEY_ID,
            aws_secret_access_key=R2_SECRET_ACCESS_KEY,
            region_name='auto',
            config=Config(
                signature_version='s3v4',
                s3={'addressing_style': 'virtual'}
            )
        )
        # Kiểm tra kết nối bằng cách list bucket
        # s3_client.list_buckets()
        print("[INFO] R2 client đã sẵn sàng và kết nối thành công!")
        return s3_client
    except Exception as e:
        print(f"[ERROR] Không thể khởi tạo R2 client: {e}")
        return None

# Khởi tạo R2 client toàn cục
s3_client = init_r2_client()

# ================= HÀM UPLOAD ẢNH LÊN CLOUDFLARE R2 =================
def upload_image_to_r2(image_path, custom_filename=None):
    """Upload ảnh lên Cloudflare R2 và trả về URL public"""
    if s3_client is None:
        return {'success': False, 'error': 'R2 client chưa được khởi tạo'}
    
    if not os.path.exists(image_path):
        return {'success': False, 'error': f'File không tồn tại: {image_path}'}
    
    try:
        # Tạo key (tên file) trên R2
        if custom_filename:
            date_folder = time.strftime('%Y%m%d')
            file_key = f"{date_folder}/{custom_filename}"
        else:
            file_key = os.path.basename(image_path)
        
        # Xác định Content-Type
        file_ext = os.path.splitext(image_path)[1].lower()
        content_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.webp': 'image/webp'
        }
        content_type = content_types.get(file_ext, 'image/jpeg')
        
        # Upload file lên R2
        print(f"[INFO] Đang upload lên R2: {file_key}")
        
        with open(image_path, 'rb') as file:
            s3_client.upload_fileobj(
                file,
                R2_BUCKET_NAME,
                file_key,
                ExtraArgs={
                    'ContentType': content_type,
                    'CacheControl': 'public, max-age=31536000, immutable'
                }
            )
        
        # Tạo URL public
        image_url = f"{R2_PUBLIC_URL.rstrip('/')}/{file_key}"
        
        print(f"[SUCCESS] Đã upload ảnh lên R2")
        print(f"         URL: {image_url}")
        return {
            'success': True,
            'image_url': image_url,
            'image_key': file_key
        }
        
    except ClientError as e:
        error_code = e.response['Error']['Code']
        error_msg = e.response['Error']['Message']
        print(f"[ERROR] R2 upload failed - {error_code}: {error_msg}")
        return {'success': False, 'error': f"{error_code}: {error_msg}"}
    except Exception as e:
        print(f"[ERROR] Không thể upload lên R2: {e}")
        return {'success': False, 'error': str(e)}

# ================= HÀM GỬI DỮ LIỆU LÊN FIREBASE =================
def send_to_firebase(detection_data, image_url=None, image_key=None):
    """Gửi dữ liệu detection và URL ảnh lên Firebase Realtime Database"""
    try:
        ref = db.reference('detections')
        timestamp = int(time.time() * 1000)
        
        firebase_data = {
            'timestamp': timestamp,
            'datetime': time.strftime('%Y-%m-%d %H:%M:%S'),
            'detection_data': detection_data,
            'image_url': image_url if image_url else '',
            'image_key': image_key if image_key else '',
            'storage': 'cloudflare_r2'
        }
        
        new_ref = ref.push(firebase_data)
        print(f"[SUCCESS] Đã gửi dữ liệu lên Firebase. Key: {new_ref.key}")
        return True
    except Exception as e:
        print(f"[ERROR] Không thể gửi lên Firebase: {e}")
        return False

def update_current_detection(detection_data, image_url=None):
    """Cập nhật detection hiện tại với URL ảnh"""
    try:
        ref = db.reference('current_detection')
        firebase_data = {
            'timestamp': int(time.time() * 1000),
            'datetime': time.strftime('%Y-%m-%d %H:%M:%S'),
            'detection_data': detection_data,
            'image_url': image_url if image_url else '',
            'last_updated': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        ref.set(firebase_data)
        print(f"[SUCCESS] Đã cập nhật current_detection trên Firebase")
        return True
    except Exception as e:
        print(f"[ERROR] Không thể cập nhật current_detection: {e}")
        return False

# ================= HÀM XỬ LÝ CHÍNH =================
def process_images():
    print(f"[INFO] Đang theo dõi thư mục: {INPUT_DIR}...")
    print(f"[INFO] Nhấn 'q' trong cửa sổ ảnh để thoát\n")
    
    if s3_client is None:
        print("[WARNING] R2 client chưa được khởi tạo, sẽ không thể upload ảnh lên Cloudflare!")
    
    frame_count = 0
    
    while True:
        files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not files:
            time.sleep(0.1)
            continue
            
        files.sort(key=lambda x: os.path.getmtime(os.path.join(INPUT_DIR, x)))
        current_file = files[0]
        input_path = os.path.join(INPUT_DIR, current_file)
        
        # Đọc ảnh
        img = cv2.imread(input_path)
        if img is None:
            print(f"[WARNING] Không thể đọc ảnh: {current_file}")
            # Chuyển file lỗi sang processed để tránh xử lý lại
            try:
                processed_path = os.path.join(PROCESSED_DIR, current_file)
                shutil.move(input_path, processed_path)
            except:
                pass
            time.sleep(0.1)
            continue
            
        print(f"\n[+] Đang xử lý: {current_file}")
        
        # Chạy model predict
        try:
            results = model.predict(source=img, conf=0.5, verbose=False)
        except Exception as e:
            print(f"[ERROR] Lỗi khi predict: {e}")
            time.sleep(0.1)
            continue
        
        # Trích xuất tên Object
        detected_objects = []
        if results and len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                detected_objects.append(class_name)
        
        # Lưu ảnh kết quả
        if results and len(results) > 0:
            annotated_img = results[0].plot()
        else:
            annotated_img = img
            
        output_filename = f"detected_{int(time.time())}_{current_file}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, annotated_img)
        
        # Upload ảnh lên Cloudflare R2
        print("[INFO] Đang upload ảnh kết quả lên Cloudflare R2...")
        r2_result = upload_image_to_r2(output_path, output_filename)
        
        image_url = None
        image_key = None
        if r2_result['success']:
            image_url = r2_result['image_url']
            image_key = r2_result['image_key']
        else:
            print(f"[WARNING] Không thể upload ảnh lên R2: {r2_result.get('error')}")
        
        # Gửi dữ liệu lên Firebase
        if detected_objects:
            object_counts = {}
            for obj in detected_objects:
                object_counts[obj] = object_counts.get(obj, 0) + 1
            
            data_to_send = {
                'main_object': detected_objects[0],
                'all_objects': detected_objects,
                'counts': object_counts,
                'total_count': len(detected_objects),
                'image_filename': output_filename
            }
            
            print(f"    -> Phát hiện: {detected_objects}")
            print(f"    -> Thống kê: {object_counts}")
            
            send_to_firebase(data_to_send, image_url, image_key)
            update_current_detection(data_to_send, image_url)
        else:
            print("    -> Không phát hiện vật thể.")
            data_to_send = {
                'main_object': 'None',
                'all_objects': [],
                'counts': {},
                'total_count': 0,
                'image_filename': output_filename
            }
            send_to_firebase(data_to_send, image_url, image_key)
            update_current_detection(data_to_send, image_url)
        
        # Hiển thị ảnh
        cv2.imshow("YOLOv8 Detection - Nhan 'q' de thoat", annotated_img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        # Dọn dẹp: di chuyển ảnh đã xử lý
        try:
            processed_path = os.path.join(PROCESSED_DIR, current_file)
            shutil.move(input_path, processed_path)
        except Exception as e:
            print(f"[ERROR] Lỗi khi di chuyển file: {e}")
        
        frame_count += 1
        time.sleep(0.5)
    
    cv2.destroyAllWindows()

# ================= MAIN =================
if __name__ == "__main__":
    print("=" * 50)
    print("CHUONG TRINH PHAT HIEN DOI TUONG VOI YOLOv8")
    print("=" * 50)
    print(f"Thu muc input: {INPUT_DIR}")
    print(f"Thu muc output: {OUTPUT_DIR}")
    print(f"Thu muc processed: {PROCESSED_DIR}")
    print("=" * 50)
    
    try:
        process_images()
    except KeyboardInterrupt:
        print("\n[INFO] Đã dừng chương trình.")
    finally:
        cv2.destroyAllWindows()
        print("[INFO] Kết thúc chương trình.")