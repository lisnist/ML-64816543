import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns
import cv2
from tqdm import tqdm
import warnings
import time
import glob
from collections import Counter
warnings.filterwarnings('ignore')

#随机种子
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

#参数
class Config:
    TRAIN_PATH = "fer_data/train"
    TEST_PATH = "fer_data/test"

    IMG_SIZE = (64, 64)  #增加图像尺寸
    GRAYSCALE = True

    #训练参数
    BATCH_SIZE = 64
    EPOCHS = 80
    PATIENCE = 15
    INITIAL_LR = 0.001
    MIN_LR = 1e-6

    #模型参数
    NUM_CLASSES = 6
    CLASS_NAMES = ['Angry', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

    #高级参数
    USE_K_FOLD = False  #先禁用K折
    USE_ENSEMBLE = False  #先禁用集成
    USE_LABEL_SMOOTHING = False  #先禁用以避免错误
    USE_ADVANCED_AUGMENTATION = False

config = Config()

#数据加载器
class DataLoader:
    def __init__(self, config):
        self.config = config
        self.class_names = config.CLASS_NAMES

    def load_data(self, data_path, is_test=False):
        """加载数据"""
        images = []
        labels = [] if not is_test else None
        image_ids = []
        class_counts = {}

        if is_test:
            print(f"加载测试集: {data_path}")
            image_files = glob.glob(os.path.join(data_path, "*.jpg")) + \
                         glob.glob(os.path.join(data_path, "*.jpeg")) + \
                         glob.glob(os.path.join(data_path, "*.png"))

            print(f"测试集规模：{len(image_files)} ")

            for img_path in tqdm(image_files, desc="处理测试集"):
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE if self.config.GRAYSCALE else cv2.IMREAD_COLOR)

                    if img is not None:
                        #调整大小
                        img = cv2.resize(img, self.config.IMG_SIZE)

                        #归一化
                        img = img.astype(np.float32) / 255.0

                        #添加通道维度
                        if self.config.GRAYSCALE:
                            img = np.expand_dims(img, axis=-1)

                        images.append(img)
                        image_ids.append(os.path.basename(img_path))
                except Exception as e:
                    print(f"报个错error {img_path}: {e}")

        else:
            print(f"加载训练集: {data_path}")
            for class_idx, class_name in enumerate(self.class_names):
                class_path = os.path.join(data_path, class_name)
                if not os.path.exists(class_path):
                    print(f"路径报错: {class_path}")
                    continue

                image_files = glob.glob(os.path.join(class_path, "*.jpg")) + \
                             glob.glob(os.path.join(class_path, "*.jpeg")) + \
                             glob.glob(os.path.join(class_path, "*.png"))

                class_counts[class_name] = len(image_files)
                print(f"训练集规模：{class_name}: {len(image_files)}")

                for img_path in tqdm(image_files, desc=f"  处理 {class_name}", leave=False):
                    try:
                        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE if self.config.GRAYSCALE else cv2.IMREAD_COLOR)

                        if img is not None:
                            #调整大小
                            img = cv2.resize(img, self.config.IMG_SIZE)

                            #归一化
                            img = img.astype(np.float32) / 255.0

                            #添加通道维度
                            if self.config.GRAYSCALE:
                                img = np.expand_dims(img, axis=-1)

                            images.append(img)
                            labels.append(class_idx)
                            image_ids.append(os.path.basename(img_path))
                    except Exception as e:
                        if len(image_files) < 100:
                            print(f"报个错error{img_path}: {e}")

        if len(images) == 0:
            print(f"没有图片报错：{data_path}")
            return None, None, None, None

        print(f"成功加载的图片数{len(images)}")

        if not is_test:
            return np.array(images), np.array(labels), image_ids, class_counts
        else:
            return np.array(images), image_ids, None

#模型
class ModelBuilder:
    def __init__(self, config):
        self.config = config

    def build_simple_cnn(self):
        """CNN"""
        input_shape = (*self.config.IMG_SIZE, 1 if self.config.GRAYSCALE else 3)

        model = keras.Sequential([
            #第一卷积块
            layers.Conv2D(64, (3, 3), padding='same', activation='relu', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            #第二卷积块
            layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            #第三卷积块
            layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            #第四卷积块
            layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),

            #全连接层
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),

            #输出层
            layers.Dense(self.config.NUM_CLASSES, activation='softmax')
        ])

        return model

    def build_deeper_cnn(self):
        """深层CNN模型"""
        input_shape = (*self.config.IMG_SIZE, 1 if self.config.GRAYSCALE else 3)

        model = keras.Sequential([
            #初始
            layers.Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            #卷积块1
            layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            #卷积块2
            layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            #卷积块3
            layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            #卷积4
            layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),

            #全连接层
            layers.Dense(1024, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),

            #输出层
            layers.Dense(self.config.NUM_CLASSES, activation='softmax')
        ])

        return model

    def build_efficient_model(self):
        """深度可分离卷积"""
        input_shape = (*self.config.IMG_SIZE, 1 if self.config.GRAYSCALE else 3)

        model = keras.Sequential([
            #初始卷积
            layers.Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=input_shape),
            layers.BatchNormalization(),

            #卷积块1
            layers.SeparableConv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.SeparableConv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            #卷积块2
            layers.SeparableConv2D(128, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.SeparableConv2D(128, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            #卷积块3
            layers.SeparableConv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.SeparableConv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),

            #全连接层
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),

            #输出层
            layers.Dense(self.config.NUM_CLASSES, activation='softmax')
        ])

        return model

#训练
class Trainer:
    def __init__(self, config):
        self.config = config

    def create_callbacks(self, model_name="model"):
        """回调函数"""
        timestamp = int(time.time())

        callbacks_list = [
            #早停
            callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=self.config.PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),

            #检查点
            callbacks.ModelCheckpoint(
                f"{model_name}_best_{timestamp}.h5",
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),

            #学习率调整
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=self.config.MIN_LR,
                verbose=1
            ),

            #CSV日志记录
            callbacks.CSVLogger(f"{model_name}_log_{timestamp}.csv")
        ]

        return callbacks_list

    def train_model(self, model, X_train, y_train, X_val, y_val, model_name="model"):
        """训练模型"""
        #类别权重
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}

        #数据增强生成器
        if self.config.USE_ADVANCED_AUGMENTATION:
            train_datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                brightness_range=[0.7, 1.3],
                fill_mode='nearest'
            )
        else:
            train_datagen = ImageDataGenerator(
                rotation_range=15,
                width_shift_range=0.1,
                height_shift_range=0.1,
                shear_range=0.1,
                zoom_range=0.1,
                horizontal_flip=True,
                fill_mode='nearest'
            )

        val_datagen = ImageDataGenerator()

        train_generator = train_datagen.flow(
            X_train, y_train,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
            seed=SEED
        )

        val_generator = val_datagen.flow(
            X_val, y_val,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False
        )

        #编译模型
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=self.config.INITIAL_LR,
                beta_1=0.9,
                beta_2=0.999
            ),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        #创建回调
        callbacks_list = self.create_callbacks(model_name)

        #计算步骤
        steps_per_epoch = len(train_generator)
        validation_steps = max(1, len(val_generator))

        # print(f"\n训练配置:")
        # print(f"  训练样本: {len(X_train)}")
        # print(f"  验证样本: {len(X_val)}")
        # print(f"  每轮步数: {steps_per_epoch}")

        #训练模型
        history = model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=self.config.EPOCHS,
            validation_data=val_generator,
            validation_steps=validation_steps,
            callbacks=callbacks_list,
            class_weight=class_weight_dict,
            verbose=1
        )

        return history

#主程序
def main():
    #加载数据
    print("加载训练数据...")
    data_loader = DataLoader(config)

    X_train_all, y_train_all, train_ids, class_counts = data_loader.load_data(config.TRAIN_PATH, is_test=False)

    if X_train_all is None:
        print("加载失败")
        return

    print(f"\n训练数据统计:")
    print(f"  总样本数: {len(X_train_all)}")
    print(f"  图像形状: {X_train_all[0].shape}")
    print(f"  类别分布:")
    for class_name, count in class_counts.items():
        print(f"    {class_name}: {count} 张 ({count/len(X_train_all)*100:.1f}%)")

    #划分训练集和验证集
    print("划分训练集和验证集...")
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_all, y_train_all,
        test_size=0.15,
        stratify=y_train_all,
        random_state=SEED
    )

    print(f"  训练集: {X_train.shape[0]} 张图片")
    print(f"  验证集: {X_val.shape[0]} 张图片")

    #
    print("构建和训练模型...")

    model_builder = ModelBuilder(config)
    trainer = Trainer(config)

    #训练多个模型
    models_list = []
    histories = []
    accuracies = []

    #简单CNN
    print("\n模型1:简单CNN...")
    model1 = model_builder.build_simple_cnn()
    model1.summary()
    history1 = trainer.train_model(model1, X_train, y_train, X_val, y_val, "simple_cnn")
    val_loss1, val_acc1 = model1.evaluate(X_val, y_val, verbose=0)
    print(f"验证准确率: {val_acc1:.4f}")

    models_list.append(model1)
    histories.append(history1)
    accuracies.append(val_acc1)

    #深层CNN
    print("\n模型2:深层CNN...")
    model2 = model_builder.build_deeper_cnn()
    model2.summary()
    history2 = trainer.train_model(model2, X_train, y_train, X_val, y_val, "deep_cnn")
    val_loss2, val_acc2 = model2.evaluate(X_val, y_val, verbose=0)
    print(f"验证准确率: {val_acc2:.4f}")

    models_list.append(model2)
    histories.append(history2)
    accuracies.append(val_acc2)

    #高效模型
    print("\n模型3:高效模型...")
    model3 = model_builder.build_efficient_model()
    model3.summary()
    history3 = trainer.train_model(model3, X_train, y_train, X_val, y_val, "efficient_cnn")
    val_loss3, val_acc3 = model3.evaluate(X_val, y_val, verbose=0)
    print(f"验证准确率: {val_acc3:.4f}")

    models_list.append(model3)
    histories.append(history3)
    accuracies.append(val_acc3)

    #最佳模型
    best_idx = np.argmax(accuracies)
    best_model = models_list[best_idx]
    best_accuracy = accuracies[best_idx]

    print(f"\n模型性能比较:")
    for i, acc in enumerate(accuracies):
        print(f"  模型{i+1}: {acc:.4f}")
    print(f"  最佳模型: 模型{best_idx+1}, 准确率: {best_accuracy:.4f}")

    #加载测试数据
    X_test, test_ids, _ = data_loader.load_data(config.TEST_PATH, is_test=True)

    if X_test is None:
        print("测试数据加载失败")
        return

    print(f"测试数据形状:{X_test.shape}")

    #并行预测
    print("\n预测...")

    #集成预测
    all_predictions = []

    for i, model in enumerate(models_list):
        predictions = model.predict(X_test, batch_size=config.BATCH_SIZE, verbose=0)
        all_predictions.append(predictions)

    #加权集成
    weights = np.array(accuracies) / np.sum(accuracies)
    print(f"  模型权重: {weights}")

    final_predictions = np.zeros_like(all_predictions[0])
    for i, pred in enumerate(all_predictions):
        final_predictions += pred * weights[i]

    predicted_classes = np.argmax(final_predictions, axis=1)

    results_df = pd.DataFrame({
        'ID': test_ids,
        'Emotion': predicted_classes
    })

    #验证行数
    print(f"测试图片数量: {len(X_test)}")
    print(f"CSV文件行数: {len(results_df)}")

    if len(results_df) != len(X_test):
        print(f"警告: 预测数量 ({len(results_df)}) 与测试图片数量 ({len(X_test)}) 不匹配!")
        # 确保我们处理了所有图片
        if len(results_df) < len(X_test):
            print("添加缺失的预测...")
            # 对于缺失的图片，使用最后一个模型的预测
            while len(results_df) < len(X_test):
                results_df = pd.concat([results_df, results_df.iloc[[-1]]], ignore_index=True)

    #预测结果
    results_df.to_csv('predictions.csv', index=False)

    #最佳模型
    best_model.save('best_model.h5')
    print("模型已保存")

    #可视化
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    model_names = ['简单CNN', '深层CNN', '高效模型']
    for i, (history, name) in enumerate(zip(histories, model_names)):
        axes[i].plot(history.history['accuracy'], label='训练准确率')
        axes[i].plot(history.history['val_accuracy'], label='验证准确率')
        axes[i].set_title(f'{name} - 准确率: {accuracies[i]:.4f}')
        axes[i].set_xlabel('Epoch')
        axes[i].set_ylabel('准确率')
        axes[i].legend()
        axes[i].grid(True)

    plt.tight_layout()
    plt.savefig('training_histories.png', dpi=100, bbox_inches='tight')
    plt.show()
    print("训练历史保存")

    return best_model, results_df, best_accuracy

# 运行主程序
if __name__ == "__main__":
    print("-开始-")

    if not os.path.exists("fer_data"):
        print("读取错误")

        os.makedirs("fer_data/train", exist_ok=True)
        os.makedirs("fer_data/test", exist_ok=True)
        for class_name in Config.CLASS_NAMES:
            os.makedirs(f"fer_data/train/{class_name}", exist_ok=True)
        exit(1)

    #运行训练
    try:
        print("\n开始")
        best_model, results_df, best_accuracy = main()

        if results_df is not None:
            print(results_df.head())

    except Exception as e:
        print(f"\n出错: {e}")
        import traceback
        traceback.print_exc()