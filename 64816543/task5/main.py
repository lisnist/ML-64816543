import numpy as np
import cv2
import os
from PIL import Image
from keras.models import Model
from keras.layers import Input, concatenate, Conv2D, MaxPooling2D, UpSampling2D, Reshape, Dropout
from keras.layers import Dense
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint, LearningRateScheduler
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
from tqdm import tqdm

IMG_HEIGHT, IMG_WIDTH = 576, 576
PATCH_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.003

TRAIN_IMAGE_PATH = './train/image/'
TRAIN_LABEL_PATH = './train/label/'
TEST_IMAGE_PATH = './test/image/'
OUTPUT_IMAGE_PATH = './image/'
OUTPUT_CSV_PATH = './submission.csv'


def get_unet(n_ch, patch_height, patch_width):
    """定义U-Net模型"""
    inputs = Input(shape=(n_ch, patch_height, patch_width))

    #编码器部分
    conv1 = Conv2D(32, (3, 3), activation='relu', padding='same', data_format='channels_first')(inputs)
    conv1 = Dropout(0.2)(conv1)
    conv1 = Conv2D(32, (3, 3), activation='relu', padding='same', data_format='channels_first')(conv1)
    pool1 = MaxPooling2D((2, 2))(conv1)

    conv2 = Conv2D(64, (3, 3), activation='relu', padding='same', data_format='channels_first')(pool1)
    conv2 = Dropout(0.2)(conv2)
    conv2 = Conv2D(64, (3, 3), activation='relu', padding='same', data_format='channels_first')(conv2)
    pool2 = MaxPooling2D((2, 2))(conv2)

    conv3 = Conv2D(128, (3, 3), activation='relu', padding='same', data_format='channels_first')(pool2)
    conv3 = Dropout(0.2)(conv3)
    conv3 = Conv2D(128, (3, 3), activation='relu', padding='same', data_format='channels_first')(conv3)

    #解码器部分
    up1 = UpSampling2D(size=(2, 2))(conv3)
    up1 = concatenate([conv2, up1], axis=1)
    conv4 = Conv2D(64, (3, 3), activation='relu', padding='same', data_format='channels_first')(up1)
    conv4 = Dropout(0.2)(conv4)
    conv4 = Conv2D(64, (3, 3), activation='relu', padding='same', data_format='channels_first')(conv4)

    up2 = UpSampling2D(size=(2, 2))(conv4)
    up2 = concatenate([conv1, up2], axis=1)
    conv5 = Conv2D(32, (3, 3), activation='relu', padding='same', data_format='channels_first')(up2)
    conv5 = Dropout(0.2)(conv5)
    conv5 = Conv2D(32, (3, 3), activation='relu', padding='same', data_format='channels_first')(conv5)

    #输出层
    conv6 = Conv2D(2, (1, 1), activation='relu', padding='same', data_format='channels_first')(conv5)
    conv6 = Reshape((2, patch_height * patch_width))(conv6)
    conv6 = tf.transpose(conv6, (0, 2, 1))
    conv7 = tf.keras.layers.Activation('softmax')(conv6)

    model = Model(inputs=inputs, outputs=conv7)
    model.compile(optimizer=Adam(lr=LEARNING_RATE),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model



def read_image_and_name(path):
    """读取图像文件，确保方向正确"""
    imgdir = sorted(os.listdir(path))
    imglst = []
    imgs = []

    for v in imgdir:
        if v.endswith('.jpg') or v.endswith('.png'):
            imglst.append(os.path.join(path, v))
            #使用PIL确保正确的方向
            pil_img = Image.open(os.path.join(path, v))
            #转换为RGB并保持方向
            if hasattr(pil_img, '_getexif'):
                try:
                    from PIL import ExifTags
                    for orientation in ExifTags.TAGS.keys():
                        if ExifTags.TAGS[orientation] == 'Orientation':
                            break
                    exif = dict(pil_img._getexif().items())
                    if exif.get(orientation) == 3:
                        pil_img = pil_img.rotate(180, expand=True)
                    elif exif.get(orientation) == 6:
                        pil_img = pil_img.rotate(270, expand=True)
                    elif exif.get(orientation) == 8:
                        pil_img = pil_img.rotate(90, expand=True)
                except:
                    pass

            #转换为numpy数组
            img = np.array(pil_img)
            #RGBA转RGB
            if len(img.shape) == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

            imgs.append(img)

    print(f'读取图像数量: {len(imgs)}')
    return imglst, imgs


def read_label_and_name(path):
    labeldir = sorted(os.listdir(path))
    labellst = []
    labels = []

    for v in labeldir:
        if v.endswith('.jpg') or v.endswith('.png'):
            labellst.append(os.path.join(path, v))
            #使用PIL确保正确的方向
            pil_label = Image.open(os.path.join(path, v)).convert('L')
            #转换为numpy数组
            label = np.array(pil_label)
            labels.append(label)

    print(f'读取标签数量: {len(labels)}')
    return labellst, labels


def resize_images(imgs, resize_height, resize_width):
    """调整图像大小"""
    img_resize = []
    for img in imgs:
        img_resize.append(cv2.resize(img, (resize_width, resize_height)))
    return img_resize


def crop_images(image_list, dx):
    """将图像裁剪成小块"""
    cropped_list = []
    for image in image_list:
        if len(image.shape) == 3:  #彩色图像
            h, w, _ = image.shape
            for y in range(0, h, dx):
                for x in range(0, w, dx):
                    if y + dx <= h and x + dx <= w:
                        cropped_list.append(image[y:y + dx, x:x + dx])
        else:  #灰度图像
            h, w = image.shape
            for y in range(0, h, dx):
                for x in range(0, w, dx):
                    if y + dx <= h and x + dx <= w:
                        cropped_list.append(image[y:y + dx, x:x + dx])

    return np.array(cropped_list)


def preprocess_images(images, is_label=False):
    """预处理图像"""
    processed = []
    for img in images:
        if is_label:
            #二值化，血管为1，背景为0
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(img, 127, 1, cv2.THRESH_BINARY)
            processed.append(binary)
        else:
            #提取绿色通道并归一化
            if len(img.shape) == 3:
                green_channel = img[:, :, 1]  #提取G通道
                normalized = green_channel.astype('float32') / 255.0
                processed.append(normalized)
            else:
                normalized = img.astype('float32') / 255.0
                processed.append(normalized)

    return np.array(processed)


def rle_encode(mask):
    """二值掩码转换Run-Length编码"""
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)


def mask_to_rle(mask_image):
    """将掩码图像转换为RLE编码字符串"""
    if mask_image.max() > 1:
        mask_binary = (mask_image > 127).astype(np.uint8)
    else:
        mask_binary = mask_image.astype(np.uint8)

    mask_inverted = 255 - (mask_binary * 255)

    #获取RLE编码
    rle = rle_encode(mask_inverted)
    return rle


#预测函数
def predict_full_image(model, image, patch_size=48):
    #预处理
    if len(image.shape) == 3:
        green_channel = image[:, :, 1]
        normalized = green_channel.astype('float32') / 255.0
    else:
        normalized = image.astype('float32') / 255.0

    h, w = normalized.shape
    patches = []
    positions = []

    #裁剪成小块
    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            if y + patch_size <= h and x + patch_size <= w:
                patch = normalized[y:y + patch_size, x:x + patch_size]
                patches.append(patch)
                positions.append((y, x))

    #预测每个小块
    patches_array = np.array(patches)[:, np.newaxis, ...]  #增加通道维度
    predictions = model.predict(patches_array, verbose=0)

    #重构完整图像
    full_prediction = np.zeros((h, w))
    count_map = np.zeros((h, w))

    for (y, x), pred in zip(positions, predictions):
        #提取血管概率
        pred_reshaped = pred.reshape(patch_size, patch_size, 2)
        vessel_prob = pred_reshaped[:, :, 1]  #第二个通道是血管概率

        #累加预测结果
        full_prediction[y:y + patch_size, x:x + patch_size] += vessel_prob
        count_map[y:y + patch_size, x:x + patch_size] += 1

    #平均重叠区域
    full_prediction = full_prediction / count_map

    #使用更严格的阈值减少假阳性
    binary_mask = (full_prediction > 0.7).astype(np.uint8)  #从0.5调整为0.7

    return binary_mask



def main():

    #检查路径是否存在
    paths = [TRAIN_IMAGE_PATH, TRAIN_LABEL_PATH, TEST_IMAGE_PATH, OUTPUT_IMAGE_PATH]
    for path in paths:
        if not os.path.exists(path):
            print(f"创建目录: {path}")
            os.makedirs(path, exist_ok=True)

    # ==================== 训练阶段 ====================
    print("\n1. 加载训练数据...")
    train_images_list, train_images = read_image_and_name(TRAIN_IMAGE_PATH)
    train_labels_list, train_labels = read_label_and_name(TRAIN_LABEL_PATH)

    if len(train_images) == 0 or len(train_labels) == 0:
        print("错误: 未找到训练数据，请检查路径!")
        return

    # 预处理
    print("\n2. 预处理数据...")
    X_train_processed = preprocess_images(train_images, is_label=False)
    Y_train_processed = preprocess_images(train_labels, is_label=True)

    # 裁剪成小块
    print("\n3. 裁剪图像...")
    X_train_cropped = crop_images(X_train_processed, PATCH_SIZE)
    Y_train_cropped = crop_images(Y_train_processed, PATCH_SIZE)

    print(f"训练小块数量: {X_train_cropped.shape[0]}")
    print(f"标签小块数量: {Y_train_cropped.shape[0]}")

    # 调整形状
    X_train = X_train_cropped[:, np.newaxis, ...]  # (N, 1, 48, 48)
    Y_train_flat = Y_train_cropped.reshape(Y_train_cropped.shape[0], -1)  # (N, 2304)
    Y_train_flat = Y_train_flat[..., np.newaxis]  # (N, 2304, 1)

    # 创建多类别标签
    temp = 1 - Y_train_flat
    Y_train = np.concatenate([Y_train_flat, temp], axis=2)  # (N, 2304, 2)

    print(f"X_train形状: {X_train.shape}")
    print(f"Y_train形状: {Y_train.shape}")

    # 构建模型
    print("\n4. 构建U-Net模型...")
    model = get_unet(1, PATCH_SIZE, PATCH_SIZE)
    model.summary()

    # 设置回调函数
    checkpoint = ModelCheckpoint(
        'best_model.h5',
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        verbose=1
    )

    # 训练模型
    print("\n5. 开始训练...")
    history = model.fit(
        X_train,
        Y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.2,
        callbacks=[checkpoint],
        verbose=1
    )

    # 保存最终模型
    model.save('final_model.h5')
    print("\n模型训练完成!")

    # ==================== 预测阶段 ====================
    print("\n6. 加载测试数据...")
    test_images_list, test_images = read_image_and_name(TEST_IMAGE_PATH)

    if len(test_images) == 0:
        print("错误: 未找到测试数据，请检查路径!")
        return

    # 加载最佳模型
    if os.path.exists('best_model.h5'):
        model.load_weights('best_model.h5')
        print("加载最佳模型权重...")

    # 预测每张测试图像
    print("\n7. 预测测试图像...")
    predictions = []

    for i, (img_path, img) in enumerate(tqdm(zip(test_images_list, test_images),
                                             total=len(test_images),
                                             desc="预测进度")):
        # 预测
        mask = predict_full_image(model, img, PATCH_SIZE)

        # 确保mask与原图尺寸一致
        if len(img.shape) == 3:
            h, w, _ = img.shape
        else:
            h, w = img.shape

        # 如果mask尺寸不正确，调整到原始尺寸
        if mask.shape != (h, w):
            print(f"警告: 掩码尺寸({mask.shape})与图像尺寸({h}, {w})不匹配，正在调整...")
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # 转换为要求的格式：血管为0，背景为255
        result_mask = (1 - mask) * 255

        # 保存预测结果到./image文件夹，按照1-20.jpg命名
        img_id = os.path.splitext(os.path.basename(img_path))[0]
        output_path = os.path.join(OUTPUT_IMAGE_PATH, f"{img_id}.png")
        cv2.imwrite(output_path, result_mask)

        # 获取RLE编码
        rle = mask_to_rle(result_mask)

        predictions.append({
            'Id': img_id,
            'Predicted': rle
        })

        # 显示示例（第一张图）
        if i == 0:
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[0].set_title('原始图像')
            axes[0].axis('off')

            axes[1].imshow(mask, cmap='gray')
            axes[1].set_title('预测掩码（二值）')
            axes[1].axis('off')

            axes[2].imshow(result_mask, cmap='gray')
            axes[2].set_title('最终结果（血管=0）')
            axes[2].axis('off')

            plt.tight_layout()
            plt.savefig('prediction_example.png', dpi=150)
            plt.show()

    # ==================== 生成CSV文件 ====================
    print("\n8. 生成提交文件...")
    df = pd.DataFrame(predictions)
    df.to_csv(OUTPUT_CSV_PATH, index=False)

    print(f"\n✅ 完成!")
    print(f"预测图像已保存到: {OUTPUT_IMAGE_PATH}")
    print(f"CSV结果已保存到: {OUTPUT_CSV_PATH}")
    print(f"预测了 {len(predictions)} 张图像")
    print("\n预测结果示例:")
    print(df.head())

    # 检查图像尺寸
    print("\n📊 图像尺寸检查:")
    for i, (img_path, img) in enumerate(zip(test_images_list, test_images)):
        if len(img.shape) == 3:
            h, w, _ = img.shape
        else:
            h, w = img.shape
        print(f"测试图像 {i + 1}: {w}x{h}")

    # 计算并显示统计数据
    print("\n📊 统计信息:")
    rle_lengths = df['Predicted'].apply(lambda x: len(str(x).split()) // 2)
    print(f"平均RLE片段数: {rle_lengths.mean():.1f}")
    print(f"最小RLE片段数: {rle_lengths.min()}")
    print(f"最大RLE片段数: {rle_lengths.max()}")


# ==================== 辅助函数：直接生成CSV ====================
def generate_submission_from_masks(mask_folder, output_csv='submission.csv'):
    """
    如果已经有预测好的掩码图像，可以直接转换为CSV文件
    mask_folder: 包含预测掩码图像的文件夹
    """
    mask_files = sorted([f for f in os.listdir(mask_folder) if f.endswith('.png') or f.endswith('.jpg')])

    predictions = []
    for mask_file in mask_files:
        mask_path = os.path.join(mask_folder, mask_file)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print(f"警告: 无法读取图像 {mask_file}")
            continue

        if mask.max() <= 1:
            mask = (1 - mask) * 255

        rle = mask_to_rle(mask)
        img_id = os.path.splitext(mask_file)[0]

        predictions.append({'Id': img_id, 'Predicted': rle})

    df = pd.DataFrame(predictions)
    df.to_csv(output_csv, index=False)
    print(f"已生成提交文件: {output_csv}")
    return df


# ==================== 运行主程序 ====================
if __name__ == "__main__":
    # 如果需要从现有掩码生成CSV，取消注释下面这行
    # generate_submission_from_masks('image/', 'submission.csv')

    # 运行完整的训练和预测流程
    main()