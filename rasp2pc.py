import cv2
import socket
import struct
import pickle

# 摄像头设置
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 30)

# 网络设置
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind(('0.0.0.0', 9999))  # 监听所有接口
server_socket.listen(1)
print("等待客户端连接...")

conn, addr = server_socket.accept()
print(f"客户端已连接: {addr}")

# 修改发送逻辑，确保数据完整发送
try:
    while True:
        ret, frame = camera.read()
        if not ret: break

        # 使用JPEG压缩减小数据量
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        data = pickle.dumps(buffer)

        # 先发送数据长度（使用Q格式，8字节无符号整数）
        conn.sendall(struct.pack("Q", len(data)))
        # 再发送数据本身
        conn.sendall(data)

except (BrokenPipeError, ConnectionResetError):
    print("客户端断开连接")
except KeyboardInterrupt:
    print("用户终止")
finally:
    camera.release()
    conn.close()
    server_socket.close()
    print("资源已释放")
