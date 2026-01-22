import os
import glob
import warnings
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import albumentations as A
from albumentations.pytorch import ToTensorV2
import time
import random
from tqdm import tqdm
from PIL import Image

warnings.filterwarnings('ignore')


class PlantDataset(Dataset):
    """植物图像数据集类"""

    def __init__(self, image_paths, labels=None, transform=None, is_train=True):
        """
        初始化数据集
        Args:
            image_paths: 图像路径列表
            labels: 标签列表（可选）
            transform: 数据增强/预处理
            is_train: 是否为训练模式
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.is_train = is_train

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 读取图像
        image_path = self.image_paths[idx]
        image_name = os.path.basename(image_path)  # 获取文件名

        try:
            # 使用OpenCV读取图像，保持BGR格式以便albumentations处理
            image = cv2.imread(image_path)
            if image is None:
                print(f"警告: 无法读取图像 {image_path}")
                # 返回一个空白图像作为占位符
                image = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                # 转换为RGB格式
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 应用数据增强/预处理
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']

            if self.labels is not None:
                label = self.labels[idx]
                return image, label
            else:
                # 返回图像和图像完整路径
                return image, image_name

        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {str(e)}")
            # 返回一个空图像作为占位符
            dummy_image = torch.zeros((3, 224, 224))
            if self.labels is not None:
                return dummy_image, -1
            else:
                return dummy_image, image_name


class AdvancedPlantCNN(nn.Module):
    """先进的植物分类CNN模型"""

    def __init__(self, num_classes, pretrained=True, model_type='resnet'):
        """
        初始化模型
        Args:
            num_classes: 类别数量
            pretrained: 是否使用预训练权重
            model_type: 模型类型 ('resnet', 'efficientnet', 'mobilenet')
        """
        super(AdvancedPlantCNN, self).__init__()

        self.model_type = model_type

        if model_type == 'efficientnet':
            # 尝试导入efficientnet
            try:
                from efficientnet_pytorch import EfficientNet
                self.backbone = EfficientNet.from_pretrained(
                    'efficientnet-b3') if pretrained else EfficientNet.from_name('efficientnet-b3')
                num_features = self.backbone._fc.in_features
                self.backbone._fc = nn.Identity()
                print("使用 EfficientNet-B3 作为骨干网络")
            except ImportError:
                print("未安装 efficientnet-pytorch，使用 ResNet18")
                self.backbone = models.resnet18(pretrained=pretrained)
                num_features = self.backbone.fc.in_features
                self.backbone.fc = nn.Identity()
                self.model_type = 'resnet'

        elif model_type == 'resnet':
            # ResNet18 - 更轻量，适合小数据集
            self.backbone = models.resnet18(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            print("使用 ResNet18 作为骨干网络")

        elif model_type == 'mobilenet':
            # MobileNetV2 - 轻量且高效
            self.backbone = models.mobilenet_v2(pretrained=pretrained)
            num_features = self.backbone.classifier[-1].in_features
            self.backbone.classifier[-1] = nn.Identity()
            print("使用 MobileNetV2 作为骨干网络")
        else:
            # 默认使用ResNet18
            self.backbone = models.resnet18(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            print("使用 ResNet18 作为骨干网络")

        # 自定义分类头
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # 提取特征
        features = self.backbone(x)

        # 分类
        output = self.classifier(features)

        return output


class PlantClassifier:
    """植物分类器"""

    def __init__(self, num_classes, device=None, learning_rate=0.001):
        """
        初始化分类器
        Args:
            num_classes: 类别数量
            device: 训练设备
            learning_rate: 学习率
        """
        self.num_classes = num_classes
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.learning_rate = learning_rate

        # 模型、优化器、损失函数
        self.model = None
        self.optimizer = None
        self.criterion = None
        self.scheduler = None

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

        # 类别名称
        self.class_names = None

    def build_model(self, model_type='resnet'):
        """构建模型"""
        print(f"构建 {model_type} 模型...")
        self.model = AdvancedPlantCNN(
            num_classes=self.num_classes,
            pretrained=True,
            model_type=model_type
        ).to(self.device)

        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4
        )

        # 损失函数
        self.criterion = nn.CrossEntropyLoss()

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=3,
            verbose=True
        )

        return self.model

    def train_epoch(self, train_loader, epoch):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}')
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            # 前向传播
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'Loss': running_loss / (batch_idx + 1),
                'Acc': 100. * correct / total
            })

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate(self, val_loader):
        """验证模型"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        val_loss = running_loss / len(val_loader)
        val_acc = 100. * correct / total

        return val_loss, val_acc, all_predictions, all_targets

    def train(self, train_loader, val_loader, epochs=50, patience=10):
        """训练模型"""
        print("开始训练模型...")
        best_val_acc = 0.0
        patience_counter = 0

        for epoch in range(epochs):
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, epoch)

            # 验证
            val_loss, val_acc, _, _ = self.validate(val_loader)

            # 更新学习率
            self.scheduler.step(val_acc)

            # 保存历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            print(f"Epoch {epoch + 1}/{epochs}: "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'history': self.history,
                    'class_names': self.class_names
                }, 'best_model.pth')
                print(f"保存最佳模型，验证准确率: {val_acc:.2f}%")
                patience_counter = 0
            else:
                patience_counter += 1

            # 早停
            if patience_counter >= patience:
                print(f"早停触发，最佳验证准确率: {best_val_acc:.2f}%")
                break

        # 加载最佳模型
        if os.path.exists('best_model.pth'):
            self.load_model('best_model.pth')

        return best_val_acc

    def load_model(self, model_path):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint['history']
        self.class_names = checkpoint['class_names']
        print(f"加载模型，验证准确率: {checkpoint['val_acc']:.2f}%")

    def predict(self, test_loader):
        """预测"""
        self.model.eval()
        all_predictions = []
        all_image_names = []

        with torch.no_grad():
            for inputs, image_names in tqdm(test_loader, desc='预测'):
                inputs = inputs.to(self.device)

                outputs = self.model(inputs)
                _, predicted = outputs.max(1)

                all_predictions.extend(predicted.cpu().numpy())
                all_image_names.extend(image_names)

        return all_predictions, all_image_names

    def plot_training_history(self):
        """绘制训练历史"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # 损失曲线
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('训练和验证损失')
        axes[0].legend()
        axes[0].grid(True)

        # 准确率曲线
        axes[1].plot(self.history['train_acc'], label='Train Acc')
        axes[1].plot(self.history['val_acc'], label='Val Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('训练和验证准确率')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300)
        plt.show()

    def evaluate(self, val_loader):
        """评估模型"""
        print("\n=== 模型评估 ===")

        val_loss, val_acc, predictions, targets = self.validate(val_loader)

        print(f"验证损失: {val_loss:.4f}")
        print(f"验证准确率: {val_acc:.2f}%")

        # 分类报告
        print("\n分类报告:")
        print(classification_report(targets, predictions, target_names=self.class_names))

        # 混淆矩阵
        self.plot_confusion_matrix(targets, predictions)

        return val_acc

    def plot_confusion_matrix(self, y_true, y_pred):
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title('混淆矩阵', fontsize=16)
        plt.ylabel('真实标签', fontsize=12)
        plt.xlabel('预测标签', fontsize=12)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300)
        plt.show()


class DataAnalyzer:
    """数据分析器"""

    def __init__(self, train_path):
        self.train_path = train_path
        self.class_names = []
        self.class_distribution = {}

    def analyze(self):
        """分析数据集"""
        print("=== 数据集分析 ===")

        self.class_names = sorted([d for d in os.listdir(self.train_path)
                                   if os.path.isdir(os.path.join(self.train_path, d))])
        print(f"类别数量: {len(self.class_names)}")
        print(f"类别列表: {self.class_names}")

        # 统计每个类别的图像数量
        total_images = 0
        for class_name in self.class_names:
            class_path = os.path.join(self.train_path, class_name)
            # 查找所有图像文件
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.extend(glob.glob(os.path.join(class_path, ext), recursive=True))

            self.class_distribution[class_name] = len(image_files)
            total_images += len(image_files)
            print(f"  {class_name}: {len(image_files)} 张图像")

        print(f"总计: {total_images} 张图像")

        # 可视化
        self.plot_distribution()
        return self.class_names

    def plot_distribution(self):
        """可视化类别分布"""
        plt.figure(figsize=(12, 6))
        bars = plt.bar(self.class_distribution.keys(), self.class_distribution.values())

        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{int(height)}', ha='center', va='bottom')

        plt.title('训练集类别分布', fontsize=16)
        plt.xlabel('植物类别', fontsize=12)
        plt.ylabel('图像数量', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('class_distribution.png', dpi=300)
        plt.show()


def get_transforms(is_train=True, img_size=224):
    """获取数据增强/预处理"""
    try:
        # 尝试使用新版本的API
        if is_train:
            return A.Compose([
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Resize(img_size, img_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
    except Exception as e:
        print(f"创建数据增强时出错: {e}")
        # 简化版本
        if is_train:
            return A.Compose([
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Resize(img_size, img_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])


def find_test_images(test_path):
    """查找测试图像，确保找到所有图像"""
    print(f"扫描测试目录: {test_path}")

    # 支持的图像扩展名
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG', '.bmp', '.BMP', '.tif', '.tiff']

    test_images = []
    test_image_names = []

    # 方法1：递归查找所有图像文件
    print("递归查找所有图像文件...")
    for root, dirs, files in os.walk(test_path):
        for file in files:
            file_ext = os.path.splitext(file)[1].lower()
            if file_ext in [ext.lower() for ext in image_extensions]:
                full_path = os.path.join(root, file)
                test_images.append(full_path)
                test_image_names.append(file)

    print(f"递归查找到 {len(test_images)} 张图像")

    # 方法2：如果方法1找到的不足，尝试直接匹配
    if len(test_images) < 100:
        print("直接匹配图像文件...")
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            pattern = os.path.join(test_path, ext)
            files = glob.glob(pattern, recursive=False)
            for img_file in files:
                if img_file not in test_images:
                    test_images.append(img_file)
                    test_image_names.append(os.path.basename(img_file))

    # 按文件名排序，确保顺序一致
    if test_images:
        # 按文件名排序
        sorted_data = sorted(zip(test_images, test_image_names), key=lambda x: x[1])
        test_images, test_image_names = zip(*sorted_data)
        test_images = list(test_images)
        test_image_names = list(test_image_names)

    return test_images, test_image_names


def main():
    """主函数"""
    # 设置路径
    train_path = "./dataset-for-task2/train"
    test_path = "./dataset-for-task2/test"

    # 检查路径
    if not os.path.exists(train_path):
        print(f"训练路径不存在: {train_path}")
        return

    if not os.path.exists(test_path):
        print(f"测试路径不存在: {test_path}")
        return

    print("=== 植物幼苗分类项目（深度学习版） ===")
    print(f"训练路径: {train_path}")
    print(f"测试路径: {test_path}")

    # 设置随机种子
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

    # 1. 数据分析
    print("\n1. 数据分析...")
    analyzer = DataAnalyzer(train_path)
    class_names = analyzer.analyze()
    num_classes = len(class_names)

    # 2. 准备数据
    print("\n2. 准备训练数据...")

    # 加载训练数据
    train_images = []
    train_labels = []

    for label_idx, class_name in enumerate(class_names):
        class_path = os.path.join(train_path, class_name)
        # 查找所有图像文件
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_files.extend(glob.glob(os.path.join(class_path, ext), recursive=True))

        for img_file in image_files:
            train_images.append(img_file)
            train_labels.append(label_idx)

    print(f"训练集: {len(train_images)} 张图像")

    # 3. 查找测试图像
    print("\n3. 查找测试图像...")
    test_images, test_image_names = find_test_images(test_path)

    print(f"总共找到 {len(test_images)} 张测试图像")

    if len(test_images) == 0:
        print("错误: 没有找到测试图像！")
        print("请检查测试路径是否正确，或者图像文件是否存在。")
        return

    # 显示前10个测试图像路径
    print("\n测试图像示例（前10个）:")
    for i, (img_path, img_name) in enumerate(zip(test_images[:10], test_image_names[:10])):
        print(f"  {i + 1}. {img_name} -> {img_path}")

    # 验证测试图像数量
    expected_test_count = 378  # 根据数据集要求
    if len(test_images) != expected_test_count:
        print(f"\n注意: 期望找到 {expected_test_count} 张测试图像，实际找到 {len(test_images)} 张")
        print("将继续使用找到的图像...")

    # 3. 划分训练集和验证集
    print(f"\n4. 划分训练集和验证集...")
    X_train, X_val, y_train, y_val = train_test_split(
        train_images, train_labels,
        test_size=0.2,
        random_state=seed,
        stratify=train_labels
    )

    print(f"训练集: {len(X_train)} 张图像")
    print(f"验证集: {len(X_val)} 张图像")

    # 4. 创建数据加载器
    print("\n5. 创建数据加载器...")

    # 数据增强
    train_transform = get_transforms(is_train=True, img_size=224)
    val_transform = get_transforms(is_train=False, img_size=224)
    test_transform = get_transforms(is_train=False, img_size=224)

    # 创建数据集
    train_dataset = PlantDataset(X_train, y_train, train_transform, is_train=True)
    val_dataset = PlantDataset(X_val, y_val, val_transform, is_train=False)

    print(f"创建测试数据集，包含 {len(test_images)} 张图像")
    test_dataset = PlantDataset(test_images, None, test_transform, is_train=False)

    # 验证数据集长度
    print(f"测试数据集长度: {len(test_dataset)}")

    # 创建数据加载器
    batch_size = 32

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # 重要: 测试集不要打乱，以保持顺序
        num_workers=0,
        pin_memory=False
    )

    # 检查设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")

    # 5. 训练模型
    print("\n6. 训练模型...")

    # 创建分类器
    classifier = PlantClassifier(
        num_classes=num_classes,
        device=device,
        learning_rate=0.001
    )
    classifier.class_names = class_names

    # 构建模型
    classifier.build_model(model_type='resnet')

    # 打印模型信息
    total_params = sum(p.numel() for p in classifier.model.parameters())
    trainable_params = sum(p.numel() for p in classifier.model.parameters() if p.requires_grad)
    print(f"模型总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")

    # 训练模型
    start_time = time.time()
    best_val_acc = classifier.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=30,
        patience=8
    )
    training_time = time.time() - start_time

    print(f"训练完成！耗时: {training_time:.2f}秒")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")

    # 6. 评估模型
    print("\n7. 评估模型...")
    classifier.evaluate(val_loader)

    # 绘制训练历史
    classifier.plot_training_history()

    # 7. 测试集预测
    print("\n8. 测试集预测...")
    print(f"测试加载器包含 {len(test_loader.dataset)} 张图像")

    test_predictions, predicted_image_names = classifier.predict(test_loader)

    print(f"预测了 {len(test_predictions)} 张图像")
    print(f"预测图像名称数量: {len(predicted_image_names)}")

    # 检查预测数量与测试图像数量是否一致
    if len(test_predictions) != len(test_images):
        print(f"警告: 预测数量({len(test_predictions)})与测试图像数量({len(test_images)})不匹配!")

    # 将预测索引转换为类别名称
    test_pred_labels = [class_names[idx] for idx in test_predictions]

    # 8. 生成输出文件
    print("\n9. 生成输出文件...")

    # 创建DataFrame - 确保使用正确的图像名称
    if len(predicted_image_names) == len(test_pred_labels):
        # 使用预测返回的图像名称
        image_names_for_df = predicted_image_names
        print(f"使用预测返回的图像名称，共 {len(image_names_for_df)} 个")
    else:
        # 使用原始测试图像名称
        image_names_for_df = test_image_names[:len(test_pred_labels)]
        print(f"使用原始测试图像名称，共 {len(image_names_for_df)} 个")

    # 创建DataFrame
    df = pd.DataFrame({
        'ID': image_names_for_df,
        'Category': test_pred_labels
    })

    print(f"生成的DataFrame有 {len(df)} 行")
    print(f"DataFrame列名: {df.columns.tolist()}")
    print(f"DataFrame前5行:\n{df.head()}")

    # 验证文件数量
    if len(df) < 378:
        print(f"警告: 输出文件只有 {len(df)} 行，但应该有 378 行")
        print("可能原因:")
        print("  1. 没有找到所有测试图像")
        print("  2. 预测过程中有图像处理失败")
        print("  3. 测试数据集创建不正确")

    # 检查文件是否存在，如果存在则删除
    output_file = 'plant_predictions.csv'
    if os.path.exists(output_file):
        try:
            os.remove(output_file)
            print(f"已删除旧的 {output_file} 文件")
        except PermissionError:
            print(f"警告: 无法删除 {output_file}，文件可能被其他程序占用")
            # 尝试使用不同的文件名
            output_file = 'plant_predictions_dl.csv'
            print(f"将使用新文件名: {output_file}")

    # 保存为CSV文件
    try:
        df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"预测结果已保存到: {output_file}")
        print(f"文件包含 {len(df)} 行数据")

        # 验证保存的文件
        if os.path.exists(output_file):
            saved_df = pd.read_csv(output_file)
            print(f"读取保存的文件，包含 {len(saved_df)} 行")
            print("保存的文件前5行:")
            print(saved_df.head())
    except PermissionError as e:
        print(f"保存文件时出错: {e}")
        # 尝试使用不同的文件名
        alternative_file = f'plant_predictions_{int(time.time())}.csv'
        df.to_csv(alternative_file, index=False, encoding='utf-8')
        print(f"预测结果已保存到: {alternative_file}")
        output_file = alternative_file

    # 显示前几行
    print("\n输出文件预览:")
    print(df.head(10))

    # 显示统计信息
    print("\n预测类别分布:")
    category_counts = df['Category'].value_counts()
    for category, count in category_counts.items():
        print(f"  {category}: {count} 张")

    # 9. 保存完整模型
    print("\n10. 保存模型...")

    # 保存整个模型
    model_file = 'plant_classifier_complete.pth'
    if os.path.exists(model_file):
        try:
            os.remove(model_file)
        except:
            pass  # 忽略错误

    torch.save({
        'model_state_dict': classifier.model.state_dict(),
        'optimizer_state_dict': classifier.optimizer.state_dict(),
        'history': classifier.history,
        'class_names': class_names,
        'num_classes': num_classes,
        'val_acc': best_val_acc
    }, model_file)

    print(f"模型已保存到: {model_file}")

    print(f"\n✅ 项目完成！最佳验证准确率: {best_val_acc:.2f}%")
    print(f"✅ 预测结果保存在: {output_file}")
    print(f"✅ 预测数量: {len(df)} 行")

    return best_val_acc, len(df)


if __name__ == "__main__":
    # 检查依赖
    try:
        import albumentations

        print(f"Albumentations 版本: {albumentations.__version__}")
    except ImportError:
        print("请安装 albumentations: pip install albumentations")

    try:
        import torch

        print(f"PyTorch 版本: {torch.__version__}")
    except ImportError:
        print("请安装 torch: pip install torch torchvision")

    try:
        accuracy, pred_count = main()
        print(f"\n最终预测数量: {pred_count}")
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback

        traceback.print_exc()