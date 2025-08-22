import sys
import os
import ctypes


def print_header(title):
    print(f"\n{'=' * 40}")
    print(f"{title}")
    print(f"{'=' * 40}")


def test_opencl():
    """测试OpenCL支持"""
    # 测试1: 加载OpenCL库
    print_header("测试1: OpenCL库加载")
    lib_path = "/opt/vc/lib/libbrcmOpenCL.so"
    if os.path.exists(lib_path):
        try:
            ctypes.CDLL(lib_path)
            print(f"成功加载: {lib_path}")
        except Exception as e:
            print(f"加载失败: {e}")
    else:
        print(f"库文件不存在: {lib_path}")

    # 测试2: 使用PyOpenCL检测平台
    print_header("测试2: OpenCL平台检测")
    try:
        import pyopencl as cl
        platforms = cl.get_platforms()
        if platforms:
            print(f"找到 {len(platforms)} 个OpenCL平台")
            for i, platform in enumerate(platforms):
                print(f"  平台 {i + 1}: {platform.name}")
                devices = platform.get_devices()
                if devices:
                    print(f"    设备: {devices[0].name}")
                else:
                    print("    无可用设备")
        else:
            print("未找到任何OpenCL平台")
    except ImportError:
        print("PyOpenCL未安装 (sudo pip3 install pyopencl)")
    except Exception as e:
        print(f"检测失败: {e}")

    # 测试3: OpenCV的OpenCL支持
    print_header("测试3: OpenCV OpenCL支持")
    try:
        import cv2
        print(f"OpenCV版本: {cv2.__version__}")
        if cv2.ocl.haveOpenCL():
            print("OpenCL可用")
            cv2.ocl.setUseOpenCL(True)
            devices = cv2.ocl.Device.get_all()
            if devices:
                print(f"找到 {len(devices)} 个设备")
                print(f"  设备: {devices[0].name()}")
            else:
                print("未找到设备")
        else:
            print("OpenCL不可用")
    except ImportError:
        print("OpenCV未安装 (sudo apt install python3-opencv)")
    except Exception as e:
        print(f"检测失败: {e}")


if __name__ == "__main__":
    print(f"树莓派OpenCL测试 (CPU架构: {os.uname().machine})")
    test_opencl()
    print("\n测试完成")