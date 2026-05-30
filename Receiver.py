import cv2
import socket
import numpy as np
import os
from datetime import datetime

LISTEN_IP = "0.0.0.0"  # Lắng nghe trên mọi interface mạng của máy tính này
LISTEN_PORT = 5005     # Phải khớp với PORT_DEST bên máy gởi

# @brief Listens for incoming UDP packets containing JPEG images and saves them locally.
# @param ip IP address to bind to (usually 0.0.0.0 to listen on all interfaces).
# @param port Port number to listen on.
# @return None
def receive_video(ip, port):
    # /* Initialize socket and target directory */
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server_socket.bind((ip, port))
    
    save_dir = "./ReceivedImages"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    print(f"[INFO] Listening for video stream on {ip}:{port}...")
    print(f"[INFO] Saving images to {save_dir}/")

    try:
        while True:
            # /* Receive max 65536 bytes (UDP limit) */
            print("\n-------------------------")
            print("[STATUS] Waiting for incoming frame...")
            packet, addr = server_socket.recvfrom(65536)
            
            if packet:
                print(f"[STATUS] 1. Received frame from {addr[0]}:{addr[1]}")
                
                # /* Decode the received byte array into an image */
                np_arr = np.frombuffer(packet, dtype=np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    # /* Generate timestamp and save image locally */
                    now = datetime.now()
                    date_time_str = now.strftime("%Y-%m-%d_%H-%M-%S")
                    file_path = os.path.join(save_dir, f"{date_time_str}.jpg")
                    
                    cv2.imwrite(file_path, frame)
                    print(f"         -> Saved received image at: {file_path}")
                else:
                    print("         -> [ERROR] Failed to decode the image payload.")
                    
    except KeyboardInterrupt:
        print("\n[INFO] Receiver stopped by user.")
    finally:
        # /* Close network socket */
        server_socket.close()

if __name__ == "__main__":
    receive_video(LISTEN_IP, LISTEN_PORT)