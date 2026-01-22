import os
import glob
import warnings
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, \
    ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from skimage.feature import hog, local_binary_pattern
import time
import random
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings('ignore')


class DataAnalyzer:
    """数据分析器"""

    def __init__(self, train_path):
        self.train_path = train_path
        self.class_names = []
        self.class_distribution = {}

    def analyze(self):
        print("数据集分析")

        self.class_names = sorted([d for d in os.listdir(self.train_path)
                                   if os.path.isdir(os.path.join(self.train_path, d))])
        print(f"类别数量: {len(self.class_names)}")
        print(f"类别列表: {self.class_names}")

        # 统计每个类别的图像数量
        for class_name in self.class_names:
            class_path = os.path.join(self.train_path, class_name)
            image_files = glob.glob(os.path.join(class_path, '*.jpg')) + \
                          glob.glob(os.path.join(class_path, '*.jpeg')) + \
                          glob.glob(os.path.join(class_path, '*.png'))
            self.class_distribution[class_name] = len(image_files)
            print(f"  {class_name}: {len(image_files)} 张图像")

        return self.class_names

class DataAugmentor:
    """数据增强器"""

    def __init__(self):
        self.augmentations = []

    def add_augmentation(self, augmentation_func, probability=0.5):
        """增强方法"""
        self.augmentations.append((augmentation_func, probability))

    def apply_augmentations(self, image):
        aug_image = image.copy()

        for aug_func, prob in self.augmentations:
            if random.random() < prob:
                aug_image = aug_func(aug_image)

        return aug_image

    @staticmethod
    def rotate_image(image, angle_range=(-15, 15)):
        """旋转"""
        angle = random.uniform(*angle_range)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    @staticmethod
    def flip_image(image):
        """翻转"""
        flip_code = random.choice([0, 1, -1])
        return cv2.flip(image, flip_code)

    @staticmethod
    def adjust_brightness_contrast(image, brightness_range=(-20, 20), contrast_range=(0.9, 1.1)):
        """调整亮度和对比度"""
        brightness = random.randint(*brightness_range)
        contrast = random.uniform(*contrast_range)

        if brightness != 0:
            if brightness > 0:
                shadow = brightness
                highlight = 255
            else:
                shadow = 0
                highlight = 255 + brightness
            alpha_b = (highlight - shadow) / 255
            gamma_b = shadow
            image = cv2.addWeighted(image, alpha_b, image, 0, gamma_b)

        image = cv2.addWeighted(image, contrast, image, 0, 0)
        return np.clip(image, 0, 255).astype(np.uint8)

    @staticmethod
    def add_noise(image, noise_level=0.005):
        """添加噪声"""
        noise = np.random.normal(0, noise_level * 255, image.shape).astype(np.int16)
        noisy = image.astype(np.int16) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    @staticmethod
    def random_crop(image, crop_ratio_range=(0.9, 0.95)):
        """随机裁剪"""
        h, w = image.shape[:2]
        crop_ratio = random.uniform(*crop_ratio_range)
        crop_h, crop_w = int(h * crop_ratio), int(w * crop_ratio)

        y = random.randint(0, h - crop_h)
        x = random.randint(0, w - crop_w)

        cropped = image[y:y + crop_h, x:x + crop_w]
        return cv2.resize(cropped, (w, h))

    @staticmethod
    def adjust_saturation(image, saturation_range=(0.9, 1.1)):
        """调整饱和度"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        saturation_factor = random.uniform(*saturation_range)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

class FeatureExtractor:
    """高级特征提取器"""

    def __init__(self, use_augmentation=True):
        self.target_size = (150, 150)
        self.cell_size = (12, 12)
        self.use_augmentation = use_augmentation

        if use_augmentation:
            self.augmentor = DataAugmentor()
            self.augmentor.add_augmentation(lambda img: self.augmentor.rotate_image(img), 0.4)
            self.augmentor.add_augmentation(lambda img: self.augmentor.flip_image(img), 0.4)
            self.augmentor.add_augmentation(lambda img: self.augmentor.adjust_brightness_contrast(img), 0.3)
            self.augmentor.add_augmentation(lambda img: self.augmentor.add_noise(img), 0.1)
            self.augmentor.add_augmentation(lambda img: self.augmentor.adjust_saturation(img), 0.2)

    def extract_plant_features(self, image):
        """提取植物特征"""
        image = cv2.resize(image, self.target_size)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        features = []

        # 1.颜色特征
        color_features = self.extract_color_features(image)
        features.extend(color_features)

        # 2.纹理特征
        texture_features = self.extract_texture_features(gray)
        features.extend(texture_features)

        # 3.形状特征
        shape_features = self.extract_shape_features(image)
        features.extend(shape_features)

        # 4.边缘特征
        edge_features = self.extract_edge_features(gray)
        features.extend(edge_features)

        # 5.HOG特征
        hog_features = self.extract_hog_features(gray)
        features.extend(hog_features)

        # 6.LBP特征
        lbp_features = self.extract_lbp_features(gray)
        features.extend(lbp_features)

        return np.array(features)

    def extract_color_features(self, image):
        """颜色特征"""
        features = []

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        color_spaces = {'BGR': image, 'HSV': hsv, 'LAB': lab}

        for space_name, color_space in color_spaces.items():
            for i in range(3):
                channel = color_space[:, :, i]
                features.extend([
                    np.mean(channel),
                    np.std(channel),
                    np.median(channel),
                    np.max(channel) - np.min(channel),
                    np.percentile(channel, 25),
                    np.percentile(channel, 75),
                ])

                hist, _ = np.histogram(channel.flatten(), bins=12, range=(0, 256))
                hist = hist.astype("float")
                hist /= (hist.sum() + 1e-7)
                features.extend(hist[:6])

        #植物特异性颜色特征
        g_channel = image[:, :, 1]
        r_channel = image[:, :, 2]
        b_channel = image[:, :, 0]

        green_index = np.mean(g_channel) / (np.mean(r_channel) + 1e-7)
        features.append(green_index)

        exg = 2 * g_channel - r_channel - b_channel
        features.extend([np.mean(exg), np.std(exg), np.max(exg), np.min(exg)])

        ndi = (g_channel - r_channel) / (g_channel + r_channel + 1e-7)
        features.extend([np.mean(ndi), np.std(ndi)])

        return features

    def extract_texture_features(self, gray):
        """纹理特征"""
        features = []

        distances = [1, 3]
        angles = [0, np.pi / 4]

        for d in distances:
            for angle in angles:
                sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

                magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
                orientation = np.arctan2(sobely, sobelx)

                features.extend([
                    np.mean(magnitude),
                    np.std(magnitude),
                    np.mean(orientation),
                    np.std(orientation)
                ])

        lbp = local_binary_pattern(gray, 8, 1, method='uniform')
        features.append(np.var(lbp))

        return features[:20]

    def extract_shape_features(self, image):
        """形状特征"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        shape_features = []

        _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        for binary in [binary_otsu]:
            kernel = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if len(contours) > 0:
                cnt = max(contours, key=cv2.contourArea)

                area = cv2.contourArea(cnt)
                perimeter = cv2.arcLength(cnt, True)

                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                else:
                    circularity = 0

                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = float(w) / h if h > 0 else 0
                extent = area / (w * h) if w * h > 0 else 0

                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                solidity = area / hull_area if hull_area > 0 else 0

                compactness = perimeter ** 2 / (4 * np.pi * area) if area > 0 else 0

                shape_features.extend([area, perimeter, circularity, aspect_ratio, extent, solidity, compactness])
                break

        if len(shape_features) == 0:
            shape_features = [0] * 7

        return shape_features

    def extract_edge_features(self, gray):
        """边缘特征"""
        features = []

        edges_canny = cv2.Canny(gray, 30, 100)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)

        for edge_map in [edges_canny, laplacian, sobel_magnitude]:
            if edge_map.size > 0:
                edge_pixels = np.sum(edge_map > np.percentile(edge_map.flatten(), 95))
                edge_density = edge_pixels / edge_map.size
                features.append(edge_density)
            else:
                features.append(0)

        return features

    def extract_hog_features(self, gray):
        """HOG特征"""
        try:
            hog_feat = hog(
                gray,
                orientations=12,
                pixels_per_cell=self.cell_size,
                cells_per_block=(3, 3),
                visualize=False,
                feature_vector=True
            )
            step = max(1, len(hog_feat) // 40)
            return hog_feat[::step][:40]
        except:
            return [0] * 40

    def extract_lbp_features(self, gray):
        """LBP特征"""
        features = []
        radii = [1, 2, 3]
        n_points = [8, 12, 16]

        for radius, n_point in zip(radii, n_points):
            lbp = local_binary_pattern(gray, n_point, radius, method='uniform')
            hist, _ = np.histogram(lbp.ravel(), bins=n_point + 2, range=(0, n_point + 2))
            hist = hist.astype("float")
            hist /= (hist.sum() + 1e-7)
            features.extend(hist[:8])

        return features

    def extract_features_batch(self, image_paths, labels=None, augment=False, augment_factor=2):
        """批量提取特征"""
        all_features = []
        all_labels = []

        print("开始提取特征...")
        start_time = time.time()

        for i, img_path in enumerate(image_paths):
            try:
                image = cv2.imread(img_path)
                if image is None:
                    continue

                if augment and labels is not None and self.use_augmentation:
                    features = self.extract_plant_features(image)
                    all_features.append(features)
                    all_labels.append(labels[i])

                    for _ in range(augment_factor):
                        aug_image = self.augmentor.apply_augmentations(image)
                        aug_features = self.extract_plant_features(aug_image)
                        all_features.append(aug_features)
                        all_labels.append(labels[i])
                else:
                    features = self.extract_plant_features(image)
                    all_features.append(features)

                    if labels is not None:
                        all_labels.append(labels[i])

                if (i + 1) % 50 == 0:
                    print(f"已处理 {i + 1}/{len(image_paths)} 张图像")

            except Exception as e:
                print(f"处理图像 {img_path} 时出错: {str(e)}")
                continue

        if augment and labels is not None:
            print(f"数据增强:样本数量从 {len(image_paths)} 增加到 {len(all_features)}")

        print(f"特征提取耗时: {time.time() - start_time:.2f}秒")
        print(f"共提取 {len(all_features)} 个样本的特征")

        all_features = np.array(all_features)
        all_features = np.nan_to_num(all_features, nan=0.0)

        return all_features, np.array(all_labels) if labels is not None else None

class PlantClassifier:
    """植物分类器"""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.best_model = None
        self.best_model_name = None
        self.class_names = None
        self.scaler = StandardScaler()
        self.pca = None
        self.imputer = SimpleImputer(strategy='median')
        self.feature_selector = None
        self.lda = None

    def create_stacked_ensemble(self):
        """堆叠集成模型"""
        base_learners = [
            ('rf', RandomForestClassifier(
                n_estimators=300,
                max_depth=25,
                min_samples_split=2,
                min_samples_leaf=1,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            )),
            ('xgb', xgb.XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                use_label_encoder=False,
                eval_metric='mlogloss'
            )),
            ('lgb', lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            )),
            ('svm', CalibratedClassifierCV(SVC(
                kernel='rbf',
                C=1,
                gamma='scale',
                probability=True,
                random_state=self.random_state,
                class_weight='balanced'
            ), cv=3))
        ]

        meta_learner = LogisticRegression(
            max_iter=2000,
            random_state=self.random_state,
            class_weight='balanced',
            n_jobs=-1,
            C=0.1
        )

        return StackingClassifier(
            estimators=base_learners,
            final_estimator=meta_learner,
            cv=5,
            passthrough=True,
            n_jobs=-1
        )

    def create_voting_ensemble(self):
        """投票集成模型"""
        estimators = [
            ('rf', RandomForestClassifier(
                n_estimators=350,
                max_depth=30,
                min_samples_split=3,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            )),
            ('xgb', xgb.XGBClassifier(
                n_estimators=250,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                use_label_encoder=False,
                eval_metric='mlogloss'
            )),
            ('lgb', lgb.LGBMClassifier(
                n_estimators=250,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            )),
            ('svm', SVC(
                kernel='rbf',
                C=10,
                gamma='auto',
                probability=True,
                random_state=self.random_state,
                class_weight='balanced'
            ))
        ]

        return VotingClassifier(
            estimators=estimators,
            voting='soft',
            weights=[3, 3, 3, 2],
            n_jobs=-1
        )

    def preprocess_features(self, X_train, y_train=None, X_test=None):
        """预处理特征"""
        print(f"原始特征维度: {X_train.shape[1]}")

        X_train_imputed = self.imputer.fit_transform(X_train)
        X_train_scaled = self.scaler.fit_transform(X_train_imputed)

        if y_train is not None and X_train_scaled.shape[1] > 100:
            print("特征选择...")
            rf = RandomForestClassifier(
                n_estimators=150,
                random_state=self.random_state,
                n_jobs=-1
            )
            self.feature_selector = RFE(
                estimator=rf,
                n_features_to_select=min(100, X_train_scaled.shape[1]),
                step=3
            )
            X_train_selected = self.feature_selector.fit_transform(X_train_scaled, y_train)
            print(f"特征选择后维度: {X_train_selected.shape[1]}")
        else:
            X_train_selected = X_train_scaled

        if y_train is not None:
            print("LDA降维...")
            n_components = min(len(np.unique(y_train)) - 1, X_train_selected.shape[1])
            self.lda = LinearDiscriminantAnalysis(n_components=n_components)
            X_train_processed = self.lda.fit_transform(X_train_selected, y_train)
            print(f"LDA后特征维度: {X_train_processed.shape[1]}")
        else:
            print("PCA降维...")
            self.pca = PCA(n_components=0.95, random_state=self.random_state)
            X_train_processed = self.pca.fit_transform(X_train_selected)
            print(f"PCA后特征维度: {X_train_processed.shape[1]}")

        if X_test is not None:
            X_test_imputed = self.imputer.transform(X_test)
            X_test_scaled = self.scaler.transform(X_test_imputed)

            if self.feature_selector is not None:
                X_test_selected = self.feature_selector.transform(X_test_scaled)
            else:
                X_test_selected = X_test_scaled

            if self.lda is not None:
                X_test_processed = self.lda.transform(X_test_selected)
            else:
                X_test_processed = self.pca.transform(X_test_selected)

            return X_train_processed, X_test_processed

        return X_train_processed

    def calculate_mean_f1(self, y_true, y_pred):
        """Mean F1 Score"""
        return f1_score(y_true, y_pred, average='macro')

    def train_and_evaluate_models(self, X_train, y_train, X_val, y_val):
        """训练和评估多个模型"""
        print("训练和评估多个模型：")

        models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=350,
                max_depth=30,
                min_samples_split=3,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=250,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                use_label_encoder=False,
                eval_metric='mlogloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=250,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                random_state=self.random_state
            ),
            'VotingEnsemble': self.create_voting_ensemble(),
            'StackingEnsemble': self.create_stacked_ensemble()
        }

        results = {}
        best_f1 = 0
        best_model_name = None

        for name, model in models.items():
            print(f"\n训练 {name}...")
            start_time = time.time()

            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)

                # 计算Mean F1 Score
                mean_f1 = self.calculate_mean_f1(y_val, y_pred)
                accuracy = accuracy_score(y_val, y_pred)

                training_time = time.time() - start_time

                print(f"{name} Mean F1 Score: {mean_f1:.4f}")
                print(f"{name} 准确率: {accuracy:.4f}")
                print(f"{name} 训练时间: {training_time:.2f}秒")

                results[name] = {
                    'model': model,
                    'mean_f1': mean_f1,
                    'accuracy': accuracy,
                    'time': training_time
                }

                if mean_f1 > best_f1:
                    best_f1 = mean_f1
                    best_model_name = name
                    self.best_model = model
                    self.best_model_name = name

            except Exception as e:
                print(f"训练 {name} 时出错: {str(e)}")
                continue

        for name, result in sorted(results.items(), key=lambda x: x[1]['mean_f1'], reverse=True):
            print(
                f"{name}: Mean F1={result['mean_f1']:.4f}, 准确率={result['accuracy']:.4f}, 时间={result['time']:.2f}秒")

        print(f"\n最佳model: {best_model_name} (Mean F1 Score: {best_f1:.4f})")

        return results

    def fine_tune_best_model(self, X_train, y_train, model_name):
        """微调最佳模型"""
        print(f"\n微调:{model_name}")

        if model_name == 'RandomForest':
            param_grid = {
                'n_estimators': [300, 400, 500],
                'max_depth': [25, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            base_model = RandomForestClassifier(
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            )
        elif model_name == 'XGBoost':
            param_grid = {
                'n_estimators': [200, 300, 400],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.01, 0.05, 0.1],
                'subsample': [0.7, 0.8, 0.9]
            }
            base_model = xgb.XGBClassifier(
                random_state=self.random_state,
                n_jobs=-1,
                use_label_encoder=False,
                eval_metric='mlogloss'
            )
        elif model_name == 'LightGBM':
            param_grid = {
                'n_estimators': [200, 300, 400],
                'max_depth': [6, 8, 10],
                'learning_rate': [0.01, 0.05, 0.1],
                'num_leaves': [31, 63, 127],
                'subsample': [0.7, 0.8, 0.9]
            }
            base_model = lgb.LGBMClassifier(
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            )
        elif model_name in ['VotingEnsemble', 'StackingEnsemble']:
            return self.best_model
        else:
            return self.best_model

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)

        print(f"网格搜索:{model_name}...")
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=skf,
            scoring='f1_macro',  #F1分数作为评分标准
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        print(f"最佳参数:{grid_search.best_params_}")
        print(f"最佳Mean F1 Score: {grid_search.best_score_:.4f}")

        self.best_model = grid_search.best_estimator_
        self.best_model_name = f"{model_name}_FineTuned"

        return self.best_model

    def evaluate(self, X_test, y_test):
        """评估模型"""
        print(f"\n评估({self.best_model_name})")

        y_pred = self.best_model.predict(X_test)
        y_pred_proba = self.best_model.predict_proba(X_test) if hasattr(self.best_model, 'predict_proba') else None

        # 计算Mean F1 Score
        mean_f1 = self.calculate_mean_f1(y_test, y_pred)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"Mean F1 Score: {mean_f1:.4f}")
        print(f"准确率: {accuracy:.4f}")
        print(f"错误分类: {np.sum(y_pred != y_test)}/{len(y_test)}")

        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=self.class_names))

        self.plot_confusion_matrix(y_test, y_pred)

        if y_pred_proba is not None:
            self.analyze_class_performance(y_test, y_pred, y_pred_proba)

        return mean_f1, accuracy, y_pred

    def plot_confusion_matrix(self, y_true, y_pred):
        """混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title(f'混淆矩阵 - {self.best_model_name}', fontsize=16)
        plt.ylabel('真实标签', fontsize=12)
        plt.xlabel('预测标签', fontsize=12)
        plt.tight_layout()
        plt.savefig('confusion_matrix_optimized.png', dpi=300)
        plt.show()

    def analyze_class_performance(self, y_true, y_pred, y_pred_proba):
        """分析每个类别的性能"""
        print("\n性能分析")

        class_f1_scores = []
        class_accuracies = []
        class_confidences = []

        for i, class_name in enumerate(self.class_names):
            class_indices = np.where(y_true == i)[0]

            if len(class_indices) > 0:
                #类别F1分数
                y_true_binary = (y_true == i)
                y_pred_binary = (y_pred == i)
                class_f1 = f1_score(y_true_binary, y_pred_binary)
                class_f1_scores.append(class_f1)

                #准确率
                class_correct = np.sum(y_pred[class_indices] == y_true[class_indices])
                class_accuracy = class_correct / len(class_indices)
                class_accuracies.append(class_accuracy)

                #平均置信度
                class_confidences_values = y_pred_proba[class_indices, i]
                avg_confidence = np.mean(class_confidences_values)
                class_confidences.append(avg_confidence)

                print(f"{class_name}: F1={class_f1:.4f}, 准确率={class_accuracy:.4f}, 平均置信度={avg_confidence:.4f}")

        avg_class_f1 = np.mean(class_f1_scores)
        std_class_f1 = np.std(class_f1_scores)
        avg_class_accuracy = np.mean(class_accuracies)
        avg_confidence = np.mean(class_confidences)

        print(f"\n平均F1分数: {avg_class_f1:.4f} (±{std_class_f1:.4f})")
        print(f"平均准确率: {avg_class_accuracy:.4f}")
        print(f"平均预测置信度: {avg_confidence:.4f}")

        if len(class_f1_scores) > 0:
            hardest_class_idx = np.argmin(class_f1_scores)
            hardest_class = self.class_names[hardest_class_idx]
            print(f"最难分类的类别: {hardest_class} (F1: {class_f1_scores[hardest_class_idx]:.4f})")

    def save_model(self, filename='plant_classifier_f1.pkl'):
        """保存模型"""
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'scaler': self.scaler,
            'pca': self.pca,
            'lda': self.lda,
            'imputer': self.imputer,
            'feature_selector': self.feature_selector,
            'class_names': self.class_names
        }

        joblib.dump(model_data, filename)
        print(f"模型已保存到 {filename}")


def main():
    """主函数"""
    train_path = "./dataset-for-task1/train"
    test_path = "./dataset-for-task1/test"

    #数据分析
    print("\n数据分析...")
    analyzer = DataAnalyzer(train_path)
    class_names = analyzer.analyze()

    print("\n加载数据...")

    train_images = []
    train_labels = []

    for label_idx, class_name in enumerate(class_names):
        class_path = os.path.join(train_path, class_name)
        image_files = glob.glob(os.path.join(class_path, '*.jpg')) + \
                      glob.glob(os.path.join(class_path, '*.jpeg')) + \
                      glob.glob(os.path.join(class_path, '*.png'))

        for img_file in image_files:
            train_images.append(img_file)
            train_labels.append(label_idx)

    test_images = []
    test_image_names = []

    test_files = glob.glob(os.path.join(test_path, '*.jpg')) + \
                 glob.glob(os.path.join(test_path, '*.jpeg')) + \
                 glob.glob(os.path.join(test_path, '*.png'))

    for img_file in test_files:
        test_images.append(img_file)
        test_image_names.append(os.path.basename(img_file))

    print(f"训练集: {len(train_images)} 张图像")
    print(f"测试集: {len(test_images)} 张图像")

    print("\n特征提取...")
    feature_extractor = FeatureExtractor(use_augmentation=True)

    X_train, y_train = feature_extractor.extract_features_batch(
        train_images, train_labels, augment=True, augment_factor=2
    )

    X_test, _ = feature_extractor.extract_features_batch(
        test_images, augment=False
    )

    print(f"\n训练特征维度: {X_train.shape}")
    print(f"测试特征维度: {X_test.shape}")

    #划分训练验证集
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    print(f"\n训练集: {X_train_split.shape[0]} 个样本")
    print(f"验证集: {X_val.shape[0]} 个样本")

    print("\n模型训练")
    classifier = PlantClassifier(random_state=42)
    classifier.class_names = class_names

    X_train_processed, X_val_processed = classifier.preprocess_features(
        X_train_split, y_train_split, X_val
    )

    results = classifier.train_and_evaluate_models(
        X_train_processed, y_train_split, X_val_processed, y_val
    )

    best_model_name = classifier.best_model_name
    classifier.fine_tune_best_model(X_train_processed, y_train_split, best_model_name)

    mean_f1, accuracy, y_val_pred = classifier.evaluate(X_val_processed, y_val)

    print(f"\n最终模型验证集Mean F1 Score: {mean_f1:.4f}")
    print(f"最终模型验证集准确率: {accuracy:.4f}")


    print("\n预测...")

    X_test_imputed = classifier.imputer.transform(X_test)
    X_test_scaled = classifier.scaler.transform(X_test_imputed)

    if classifier.feature_selector is not None:
        X_test_selected = classifier.feature_selector.transform(X_test_scaled)
    else:
        X_test_selected = X_test_scaled

    if classifier.lda is not None:
        X_test_processed = classifier.lda.transform(X_test_selected)
    else:
        X_test_processed = classifier.pca.transform(X_test_selected)

    test_predictions = classifier.best_model.predict(X_test_processed)
    test_pred_labels = [class_names[idx] for idx in test_predictions]



    df = pd.DataFrame({
        'ID': test_image_names,
        'Category': test_pred_labels
    })

    output_file = 'plant_predictions.csv'
    df.to_csv(output_file, index=False, encoding='utf-8')

    print("\n完成")

    #保存模型
    classifier.save_model()


    return mean_f1, accuracy


if __name__ == "__main__":
    mean_f1, accuracy = main()