import cv2
import socket
import time
import os
import subprocess
from datetime import datetime

SEND_CYCLE_TIME = 1
#IP_DEST = "192.168.1.29" #WIFI ANPHU
IP_DEST = "172.20.10.2" #WIFI AN
PORT_DEST = 5005

def stream_video(ip_dest, port_dest):
    # /* Initialize socket and target directory */
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest_address = (ip_dest, port_dest)
    save_dir = "./CapturedImages"
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    print(f"[INFO] Streaming to {ip_dest}:{port_dest} every {SEND_CYCLE_TIME}s...")

    try:
        while True:
            print("\n-------------------------")
            now = datetime.now()
            date_time_str = now.strftime("%Y-%m-%d_%H-%M-%S")
            file_path = os.path.join(save_dir, f"{date_time_str}.jpg")

            print("[STATUS] 1. Capturing image via libcamera...")
            # /* Call system command to capture image with 500ms warmup (-t 500) */
            capture_cmd = ["rpicam-jpeg", "-o", file_path, "--width", "640", "--height", "480", "--nopreview", "-t", "500"]
            subprocess.run(capture_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            if not os.path.exists(file_path):
                print("[ERROR] Failed to grab frame via command line.")
                break

            print(f"         -> Saved at: {file_path}")

            print("[STATUS] 2. Reading and encoding for UDP...")
            # /* Read the saved image */
            frame = cv2.imread(file_path)
            
            if frame is not None:
                # /* Encode frame as JPEG */
                result, encoded_frame = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                
                if result:
                    try:
                        # /* Send data over UDP */
                        client_socket.sendto(encoded_frame.tobytes(), dest_address)
                        print("         -> Sent successfully!")
                    except Exception as e:
                        print(f"         -> [ERROR] Failed to send: {e}")
            else:
                print("[ERROR] Could not read the saved image.")

            print(f"[STATUS] 4. Sleeping for {SEND_CYCLE_TIME} seconds...")
            # /* Wait for the next cycle */
            time.sleep(SEND_CYCLE_TIME)

    except KeyboardInterrupt:
        print("\n[INFO] Streaming stopped by user.")
    finally:
        # /* Close network socket */
        client_socket.close()

if __name__ == "__main__":
    # /* Start the video streaming process */
    stream_video(IP_DEST, PORT_DEST)
