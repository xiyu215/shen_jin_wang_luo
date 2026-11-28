import argparse
import importlib
import os
from PIL import Image
import torch
from torchvision import transforms

# 复用 1.py 中的 CNNModel 定义，避免重复维护两份网络结构
CNNModel = importlib.import_module("1").CNNModel

IMG_SIZE = 128
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cat_dog_cnn.pth")


def build_transform():
    """与训练阶段保持一致的图像预处理流水线。"""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def predict_image(image_path: str, weights_path: str = DEFAULT_WEIGHTS):
    """加载权重并对单张图片执行猫/狗二分类预测。"""
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"未找到模型权重文件: {weights_path}\n请先运行 `uv run python 1.py` 完成训练并生成权重文件。"
        )
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"未找到图片文件: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CNNModel().to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    transform = build_transform()
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        input_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        dog_prob = model(input_tensor).item()

    if dog_prob > 0.5:
        label = "Dog"
        confidence = dog_prob
    else:
        label = "Cat"
        confidence = 1.0 - dog_prob

    return label, confidence, dog_prob


def main():
    parser = argparse.ArgumentParser(description="使用训练好的 CNN 权重预测单张猫/狗图片")
    parser.add_argument("image", nargs="?", help="待预测的图片路径（不传则运行后手动输入）")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="模型权重文件路径（默认: ./cat_dog_cnn.pth）")
    args = parser.parse_args()

    image_path = args.image
    if not image_path:
        image_path = input("请输入要预测的图片路径: ").strip().strip('"').strip("'")

    label, confidence, dog_prob = predict_image(image_path, args.weights)
    print(f"图片: {image_path}")
    print(f"预测类别: {label} (置信度: {confidence * 100:.2f}%)")
    print(f"模型原始输出 P(Dog): {dog_prob:.4f}")


if __name__ == "__main__":
    main()
