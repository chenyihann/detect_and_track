import cv2
import numpy as np
import time
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger()


def check_opencl_support():
    """Check if OpenCL is available and list devices"""
    if not cv2.ocl.haveOpenCL():
        logger.error("OpenCL is not available in this OpenCV build")
        return False

    logger.info("OpenCL is available")
    cv2.ocl.setUseOpenCL(True)

    # Get OpenCL device info
    devices = cv2.ocl.getOpenCLDevices()
    if not devices:
        logger.error("No OpenCL devices found")
        return False

    for i, device in enumerate(devices):
        logger.info(f"Device {i}: {device.name()}, Type: {device.type()}")

    return True


def test_image_processing(use_gpu=True):
    """Test image processing with CPU (Mat) or GPU (UMat)"""
    # Initialize camera
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        logger.error("Cannot open camera")
        return

    # Read a single frame
    ret, frame = cap.read()
    if not ret:
        logger.error("Failed to capture frame")
        cap.release()
        return

    # Define processing parameters (similar to YellowStripeTracker)
    yellow_low = np.array([20, 90, 90])
    yellow_upper = np.array([30, 255, 255])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))

    # Choose Mat or UMat based on use_gpu flag
    if use_gpu:
        logger.info("Testing with GPU (UMat)")
        frame_data = cv2.UMat(frame)
    else:
        logger.info("Testing with CPU (Mat)")
        frame_data = frame

    # Measure processing time
    start_time = time.time()

    # Image processing operations
    blurred = cv2.GaussianBlur(frame_data, (3, 3), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, yellow_low, yellow_upper)
    dilated = cv2.dilate(mask, kernel, iterations=2)

    # Ensure data is retrieved if using UMat
    if use_gpu:
        result = cv2.UMat.get(dilated)
    else:
        result = dilated

    end_time = time.time()
    processing_time = end_time - start_time
    logger.info(f"Processing time ({'GPU' if use_gpu else 'CPU'}): {processing_time:.4f} seconds")

    # Display result (for verification)
    cv2.imshow('Processed Frame', result)
    cv2.waitKey(1)

    cap.release()
    cv2.destroyAllWindows()

    return platform_time


def main():
    """Main function to test OpenCL and image processing"""
    logger.info("Starting OpenCL test on Raspberry Pi")

    # Check OpenCL support
    if not check_opencl_support():
        logger.error("OpenCL not supported, exiting")
        return

    # Test CPU processing
    cpu_time = test_image_processing(use_gpu=False)

    # Test GPU processing
    gpu_time = test_image_processing(use_gpu=True)

    # Compare results
    if cpu_time and gpu_time:
        logger.info(f"CPU time: {cpu_time:.4f} s, GPU time: {gpu_time:.4f} s")
        if gpu_time < cpu_time:
            logger.info(f"GPU is faster by {(cpu_time - gpu_time):.4f} seconds")
        else:
            logger.info(f"CPU is faster or equal, difference: {(cpu_time - gpu_time):.4f} seconds")


if __name__ == '__main__':
    main()