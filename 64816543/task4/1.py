import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from tqdm import tqdm


IMG_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.2
SEED = 42

TRAIN_IMG_DIR = "train/"
TEST_IMG_DIR = "test/"
TRAIN_GT_FILE = "fovea_localization_train_GT.csv"



def load_data(train_img_dir, gt_file):
    """
    加载训练数据和标签
    """
    #读取标签文件
    df = pd.read_csv(gt_file)

    image_paths = []
    labels = []

    for idx, row in df.iterrows():
        #构建图像路径
        img_name = f"{int(row['data']):04d}.jpg"
        img_path = os.path.join(train_img_dir, img_name)

        if os.path.exists(img_path):
            image_paths.append(img_path)
            #读取图像获取原始尺寸，用于归一化
            img = cv2.imread(img_path)
            h, w = img.shape[:2]

            #归一化坐标到0-1范围
            x_norm = row['Fovea_X'] / w
            y_norm = row['Fovea_Y'] / h

            labels.append([x_norm, y_norm])
        else:
            print(f"警告: 图像 {img_path} 不存在")

    return np.array(image_paths), np.array(labels)

def preprocess_image(img_path, img_size=IMG_SIZE):
    """
    预处理图像：读取、调整大小、归一化
    """
    #读取图像
    img = cv2.imread(img_path)

    #确保图像读取成功
    if img is None:
        raise ValueError(f"无法读取图像: {img_path}")

    #BGR转RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = cv2.resize(img, (img_size, img_size))

    #归一化
    img = img.astype(np.float32) / 255.0

    return img


def create_data_generator(image_paths, labels, batch_size=32, img_size=IMG_SIZE, augment=True):
    """
    创建数据生成器/数据增强
    """

    def generator():
        indices = np.arange(len(image_paths))

        while True:
            # 打乱数据
            np.random.shuffle(indices)

            for start_idx in range(0, len(indices), batch_size):
                batch_indices = indices[start_idx:start_idx + batch_size]
                batch_images = []
                batch_labels = []

                for idx in batch_indices:
                    img = preprocess_image(image_paths[idx], img_size)

                    #数据增强
                    if augment:
                        #随机水平翻转
                        if np.random.random() > 0.5:
                            img = cv2.flip(img, 1)
                            #翻转标签的x坐标
                            x_flip = 1.0 - labels[idx][0]
                            label = np.array([x_flip, labels[idx][1]])
                        else:
                            label = labels[idx]

                        #随机旋转（小角度）
                        angle = np.random.uniform(-15, 15)
                        h, w = img.shape[:2]
                        center = (w // 2, h // 2)
                        M = cv2.getRotationMatrix2D(center, angle, 1.0)
                        img = cv2.warpAffine(img, M, (w, h))
                    else:
                        label = labels[idx]

                    batch_images.append(img)
                    batch_labels.append(label)

                yield np.array(batch_images), np.array(batch_labels)

    return generator




def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """
    构建基于ResNet50的回归模型
    """
    #使用预训练的ResNet50作为特征提取器
    base_model = keras.applications.ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape
    )

    #冻结预训练层的前面部分
    for layer in base_model.layers[:100]:
        layer.trainable = False

    #添加自定义层
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)

    #输出层：2个节点（x, y坐标）
    outputs = layers.Dense(2, activation='sigmoid')(x)

    model = models.Model(inputs=base_model.input, outputs=outputs)

    return model




class CombinedLoss(tf.keras.losses.Loss):
    """
    组合损失函数：MSE + 欧氏距离
    """

    def __init__(self, alpha=0.5, name='combined_loss'):
        super().__init__(name=name)
        self.alpha = alpha
        self.mse = tf.keras.losses.MeanSquaredError()

    def call(self, y_true, y_pred):
        #MSE损失
        mse_loss = self.mse(y_true, y_pred)

        #欧氏距离损失
        euclidean_loss = tf.reduce_mean(tf.sqrt(tf.reduce_sum(tf.square(y_true - y_pred), axis=1)))

        #组合损失
        combined_loss = self.alpha * mse_loss + (1 - self.alpha) * euclidean_loss

        return combined_loss




def train_model(model, train_gen, val_gen, train_steps, val_steps, epochs=EPOCHS):
    """
    训练模型
    """
    #回调函数
    callbacks_list = [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            'best_model.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]

    #编译模型
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=CombinedLoss(alpha=0.5),
        metrics=['mse', 'mae']
    )

    #训练模型
    history = model.fit(
        train_gen,
        steps_per_epoch=train_steps,
        validation_data=val_gen,
        validation_steps=val_steps,
        epochs=epochs,
        callbacks=callbacks_list,
        verbose=1
    )

    return history



def predict_and_submit(model, test_img_dir, output_file='submission.csv'):
    """
    预测测试集并生成提交文件
    """
    #获取测试图像列表
    test_images = sorted([f for f in os.listdir(test_img_dir) if f.endswith('.jpg')])

    predictions = []

    for img_name in tqdm(test_images, desc="预测测试集"):
        img_path = os.path.join(test_img_dir, img_name)

        #读取原始图像以获取尺寸
        original_img = cv2.imread(img_path)
        if original_img is None:
            print(f"警告: 无法读取测试图像 {img_path}")
            continue

        h, w = original_img.shape[:2]

        #预处理图像
        img = preprocess_image(img_path, IMG_SIZE)
        img = np.expand_dims(img, axis=0)  # 添加批次维度

        #预测
        pred_norm = model.predict(img, verbose=0)[0]

        #将归一化坐标转换回原始图像坐标
        x_pred = pred_norm[0] * w
        y_pred = pred_norm[1] * h

        #图像ID
        img_id = int(img_name.split('.')[0])

        #添加到预测列表
        predictions.append({
            'ImageID': f'{img_id}_Fovea_X',
            'value': x_pred
        })
        predictions.append({
            'ImageID': f'{img_id}_Fovea_Y',
            'value': y_pred
        })

    # 创建DataFrame并保存
    df_submission = pd.DataFrame(predictions)
    df_submission.to_csv(output_file, index=False)
    print(f"提交文件已保存到: {output_file}")

    return df_submission



def visualize_predictions(model, image_paths, labels, num_samples=5):
    """
    可视化
    """
    plt.figure(figsize=(15, 3 * num_samples))

    for i in range(min(num_samples, len(image_paths))):
        #读取原始图像
        img = cv2.imread(image_paths[i])
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        #预处理用于模型输入
        img_input = preprocess_image(image_paths[i], IMG_SIZE)
        img_input = np.expand_dims(img_input, axis=0)

        #预测
        pred_norm = model.predict(img_input, verbose=0)[0]

        #转换为原始坐标
        pred_x = pred_norm[0] * w
        pred_y = pred_norm[1] * h
        true_x = labels[i][0] * w
        true_y = labels[i][1] * h

        #绘制图像和坐标点
        plt.subplot(num_samples, 2, 2 * i + 1)
        plt.imshow(img_rgb)
        plt.scatter(true_x, true_y, c='green', s=50, label='真实坐标', marker='x')
        plt.scatter(pred_x, pred_y, c='red', s=50, label='预测坐标', marker='o')
        plt.title(f'图像 {os.path.basename(image_paths[i])}')
        plt.legend()

        #计算误差
        error = np.sqrt((true_x - pred_x) ** 2 + (true_y - pred_y) ** 2)

        #绘制坐标对比
        plt.subplot(num_samples, 2, 2 * i + 2)
        plt.bar(['真实X', '预测X', '真实Y', '预测Y'], [true_x, pred_x, true_y, pred_y])
        plt.title(f'坐标对比 (误差: {error:.2f}像素)')
        plt.ylabel('像素值')

    plt.tight_layout()
    plt.savefig('predictions_visualization.png')
    plt.show()



def main():
    #随机种子
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    #加载数据
    print("\n加载数据...")
    image_paths, labels = load_data(TRAIN_IMG_DIR, TRAIN_GT_FILE)
    print(f"加载了 {len(image_paths)} 张训练图像")

    #划分训练集和验证集
    print("\n划分训练集和验证集...")
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=VAL_SPLIT, random_state=SEED
    )
    print(f"训练集: {len(train_paths)} 张")
    print(f"验证集: {len(val_paths)} 张")

    #数据生成器
    print("\n3. 创建数据生成器...")
    train_steps = len(train_paths) // BATCH_SIZE
    val_steps = len(val_paths) // BATCH_SIZE

    train_gen = create_data_generator(train_paths, train_labels, BATCH_SIZE, augment=True)
    val_gen = create_data_generator(val_paths, val_labels, BATCH_SIZE, augment=False)

    #构建模型
    print("\n构建模型...")
    model = build_model()
    model.summary()

    #训练模型
    print("\n训练模型...")
    history = train_model(
        model,
        train_gen(),
        val_gen(),
        train_steps,
        val_steps,
        epochs=EPOCHS
    )

    #可视化训练过程
    print("\n可视化训练过程...")
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('损失函数')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.history['mse'], label='训练MSE')
    plt.plot(history.history['val_mse'], label='验证MSE')
    plt.title('均方误差')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

    #加载最佳模型
    print("\n加载最佳模型...")
    if os.path.exists('best_model.h5'):
        model.load_weights('best_model.h5')
        print("已加载最佳模型权重")

    #在验证集上评估
    print("\n在验证集上评估...")
    val_predictions = []
    val_true = []

    for i in tqdm(range(len(val_paths)), desc="评估验证集"):
        img = preprocess_image(val_paths[i], IMG_SIZE)
        img = np.expand_dims(img, axis=0)

        pred_norm = model.predict(img, verbose=0)[0]

        # 获取原始图像尺寸
        original_img = cv2.imread(val_paths[i])
        h, w = original_img.shape[:2]

        # 转换回原始坐标
        pred_x = pred_norm[0] * w
        pred_y = pred_norm[1] * h
        true_x = val_labels[i][0] * w
        true_y = val_labels[i][1] * h

        val_predictions.extend([pred_x, pred_y])
        val_true.extend([true_x, true_y])

    #计算MSE
    mse = mean_squared_error(val_true, val_predictions)
    print(f"验证集MSE: {mse:.4f}")

    #计算平均欧氏距离误差
    errors = []
    for i in range(0, len(val_predictions), 2):
        pred_point = np.array([val_predictions[i], val_predictions[i + 1]])
        true_point = np.array([val_true[i], val_true[i + 1]])
        error = np.linalg.norm(pred_point - true_point)
        errors.append(error)

    avg_error = np.mean(errors)
    print(f"平均欧氏距离误差: {avg_error:.2f} 像素")

    #可视化部分预测结果
    print("\n可视化预测结果...")
    visualize_predictions(model, val_paths[:5], val_labels[:5])

    #预测测试集并生成提交文件
    print("\n预测测试集并生成提交文件...")
    submission = predict_and_submit(model, TEST_IMG_DIR)

    print(f"提交文件已生成: submission.csv")


if __name__ == "__main__":
    main()