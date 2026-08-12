"""
树莓派端推理脚本 - 潜叶蝇检测 (NCNN 版)
使用 NCNN 格式模型在树莓派上运行，比 ONNX Runtime 快 2-5 倍

使用方法:
  python inference_ncnn.py --image test.jpg          # 单张图片
  python inference_ncnn.py --video test.mp4          # 视频
  python inference_ncnn.py --webcam 0                # 摄像头实时检测
  python inference_ncnn.py --benchmark               # 性能基准测试

依赖安装（树莓派上）:
  pip install opencv-python numpy ncnn
"""
import argparse
import cv2
import numpy as np
from pathlib import Path
import time

CLASS_NAME = "潜叶蝇"
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45
COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)


def load_ncnn_model(param_path, bin_path):
    """加载 NCNN 模型"""
    try:
        import ncnn

        net = ncnn.Net()
        # 树莓派优化设置
        net.opt.use_vulkan_compute = False  # 树莓派无 Vulkan
        net.opt.use_bf16_storage = True     # BF16 加速 (ARMv8.2+)
        # net.opt.use_fp16_storage = True   # FP16 加速 (如果模型支持)

        net.load_param(str(param_path))
        net.load_model(str(bin_path))
        print(f"NCNN 模型加载成功")
        print(f"  param: {param_path}")
        print(f"  bin: {bin_path}")
        return net
    except ImportError:
        print("请安装 ncnn: pip install ncnn")
        return None
    except Exception as e:
        print(f"模型加载失败: {e}")
        return None


def letterbox(image, target_size=320):
    """
    NCNN 预处理: resize + padding
    返回归一化后的 blob (1, 3, H, W)
    """
    h, w = image.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w, new_h = int(w * scale), int(h * scale)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2

    resized = cv2.resize(image, (new_w, new_h))
    padded = cv2.copyMakeBorder(resized, pad_y, target_size - new_h - pad_y,
                                pad_x, target_size - new_w - pad_x,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))

    # HWC -> CHW + 归一化
    blob = padded.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))
    blob = np.expand_dims(blob, 0)
    return blob, scale, pad_x, pad_y


def infer_ncnn(net, image, target_size=320):
    """NCNN 推理"""
    import ncnn

    h, w = image.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w, new_h = int(w * scale), int(h * scale)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2

    # resize + padding
    resized = cv2.resize(image, (new_w, new_h))
    padded = cv2.copyMakeBorder(resized, pad_y, target_size - new_h - pad_y,
                                pad_x, target_size - new_w - pad_x,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))

    # NCNN Mat 格式输入
    ncnn_in = ncnn.Mat.from_pixels(padded, ncnn.Mat.PixelType.BGR2RGB, target_size, target_size)
    ncnn_in = ncnn_in.substract_mean_normalize([], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])

    with net.create_extractor() as ex:
        ex.input("in0", ncnn_in)
        t0 = time.perf_counter()
        _, ncnn_out = ex.extract("out0")
        elapsed = (time.perf_counter() - t0) * 1000

    # NCNN 输出解析: [5, 2100] 格式 (cx, cy, w, h, conf)
    predictions = np.array(ncnn_out)  # [5, 2100]

    boxes = []
    scores = []
    class_ids = []

    for pred in predictions.T:  # 遍历 2100 个预测
        cx, cy, w, h, conf = pred[:5]
        if conf < CONF_THRESHOLD:
            continue

        # 反向 letterbox 变换
        cx = (cx * target_size - pad_x) / scale
        cy = (cy * target_size - pad_y) / scale
        w = w * target_size / scale
        h = h * target_size / scale

        x1 = max(0, cx - w / 2)
        y1 = max(0, cy - h / 2)
        x2 = min(image.shape[1], cx + w / 2)
        y2 = min(image.shape[0], cy + h / 2)

        boxes.append([x1, y1, x2, y2])
        scores.append(float(conf))
        class_ids.append(0)  # 只有潜叶蝇一个类别

    # NMS (NCNN 输出通常已做 NMS，但这里再做一次确保干净)
    if boxes:
        indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD, IOU_THRESHOLD)
        if len(indices) > 0:
            indices = indices.flatten() if isinstance(indices, np.ndarray) else indices
            boxes = [boxes[i] for i in indices]
            scores = [scores[i] for i in indices]
            class_ids = [class_ids[i] for i in indices]

    return boxes, scores, class_ids, elapsed


def draw_boxes(image, boxes, scores, class_ids, fps=None):
    """绘制检测框和 FPS"""
    for box, score, cls_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), COLOR, 2)
        label = f"{CLASS_NAME} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - th - 6), (x1 + tw + 6, y1), COLOR, -1)
        cv2.putText(image, label, (x1 + 3, y1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)

    if fps is not None:
        cv2.putText(image, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return image


def infer_image(net, image_path, target_size=320):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"无法读取图片: {image_path}")
        return

    boxes, scores, class_ids, elapsed = infer_ncnn(net, image, target_size)
    result = draw_boxes(image, boxes, scores, class_ids)
    print(f"检测到 {len(boxes)} 个目标 | 推理耗时: {elapsed:.1f}ms")

    out_path = image_path.parent / f"{image_path.stem}_result{image_path.suffix}"
    cv2.imwrite(str(out_path), result)
    print(f"结果已保存: {out_path}")

    cv2.imshow("Detection", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def infer_stream(net, cap, target_size=320, skip_frames=0):
    """流式推理"""
    fps_counter = 0
    fps_timer = time.perf_counter()
    fps_display = 0
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
            frame_count += 1
            continue
        frame_count += 1

        boxes, scores, class_ids, _ = infer_ncnn(net, frame, target_size)

        fps_counter += 1
        now = time.perf_counter()
        if now - fps_timer >= 1.0:
            fps_display = fps_counter / (now - fps_timer)
            fps_counter = 0
            fps_timer = now

        frame = draw_boxes(frame, boxes, scores, class_ids, fps_display)
        cv2.imshow("Leaf Miner Detection (NCNN)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def infer_video(net, video_path, target_size=320, skip_frames=2):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    print(f"视频推理中... 跳帧: {skip_frames}")
    infer_stream(net, cap, target_size, skip_frames)


def infer_webcam(net, camera_id=0, target_size=320):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"无法打开摄像头: {camera_id}")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("摄像头已打开, 按 'q' 退出")
    infer_stream(net, cap, target_size, skip_frames=0)


def benchmark(net, target_size=320, iterations=100):
    """NCNN 性能基准测试"""
    print(f"\n{'='*50}")
    print(f"NCNN 性能基准测试 ({iterations} 次迭代)")
    print(f"{'='*50}")

    dummy = np.zeros((target_size, target_size, 3), dtype=np.uint8)

    # 预热
    for _ in range(10):
        infer_ncnn(net, dummy, target_size)

    times = []
    for i in range(iterations):
        _, _, _, elapsed = infer_ncnn(net, dummy, target_size)
        times.append(elapsed)

    times = np.array(times)
    print(f"  平均: {times.mean():.1f}ms")
    print(f"  中位数: {np.median(times):.1f}ms")
    print(f"  最快: {times.min():.1f}ms")
    print(f"  最慢: {times.max():.1f}ms")
    print(f"  等效 FPS: {1000/times.mean():.1f}")
    print(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(description="树莓派端-潜叶蝇检测 (NCNN 优化版)")
    parser.add_argument("--param", type=str,
                        default="model.ncnn.param",
                        help="NCNN param 文件路径")
    parser.add_argument("--bin", type=str,
                        default="model.ncnn.bin",
                        help="NCNN bin 文件路径")
    parser.add_argument("--image", type=str, help="输入图片路径")
    parser.add_argument("--video", type=str, help="输入视频路径")
    parser.add_argument("--webcam", type=int, default=None, help="摄像头 ID")
    parser.add_argument("--benchmark", action="store_true", help="性能基准测试")
    parser.add_argument("--size", type=int, default=320, help="输入图片大小")
    parser.add_argument("--no-skip", action="store_true", help="视频不跳帧")
    args = parser.parse_args()

    net = load_ncnn_model(args.param, args.bin)
    if net is None:
        return

    if args.benchmark:
        benchmark(net, args.size)
        return

    if args.image:
        infer_image(net, Path(args.image), args.size)
    elif args.video:
        skip = 0 if args.no_skip else 2
        infer_video(net, args.video, args.size, skip)
    elif args.webcam is not None:
        infer_webcam(net, args.webcam, args.size)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
