import cv2
import socket
import struct
import pickle

# 网络设置
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
host_ip = '192.168.43.246'  # 树莓派IP
port = 9999

print(f"尝试连接 {host_ip}:{port}...")
client_socket.connect((host_ip, port))
print("连接成功！开始接收视频...")

data = b""
# 修改接收逻辑，确保完整接收数据
payload_size = struct.calcsize("Q")  # 改为8字节长度头

try:
    while True:
        # 获取长度头
        while len(data) < payload_size:
            packet = client_socket.recv(4096)
            if not packet: break
            data += packet

        if len(data) < payload_size:
            break

        msg_size = struct.unpack("Q", data[:payload_size])[0]
        data = data[payload_size:]

        # 获取帧数据
        while len(data) < msg_size:
            packet = client_socket.recv(4096)
            if not packet: break
            data += packet

        if len(data) < msg_size:
            break

        frame_data = data[:msg_size]
        data = data[msg_size:]

        # 反序列化并解码JPEG
        buffer = pickle.loads(frame_data)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

        cv2.imshow('remote', frame)
        if cv2.waitKey(1) == ord('q'):
            break
except (ConnectionResetError, ConnectionError) as e:
    print(f"错误: {e}")
except KeyboardInterrupt:
    print("用户终止")
finally:
    client_socket.close()
    cv2.destroyAllWindows()
    print("连接已关闭")

