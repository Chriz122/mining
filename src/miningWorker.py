import shutil
import cv2
from pathlib import Path
from ultralytics import YOLO 
import numpy as np
from scipy.optimize import linear_sum_assignment
import random

class MiningWorker():
    """負責執行 YOLO 推論與cv2.imwrite"""
    def __init__(self, params):
        super().__init__()
        self.params = params

    def _create_working_dataset_copy(self, dataset_root: Path) -> Path:
        """建立 dataset 的 working copy，避免 move=True 直接改動原始資料集。"""
        if not dataset_root.exists():
            raise FileNotFoundError(f"找不到 dataset_root: {dataset_root}")
        if not dataset_root.is_dir():
            raise NotADirectoryError(f"dataset_root 不是資料夾: {dataset_root}")

        base_dst = dataset_root.parent / f"{dataset_root.name}_working"
        dst = base_dst
        suffix = 1
        while dst.exists():
            dst = dataset_root.parent / f"{dataset_root.name}_working_{suffix}"
            suffix += 1

        print("\n" + "=" * 60)
        print("move=True：為避免改動原始 dataset，將先建立 working copy")
        print(f"來源: {dataset_root}")
        print(f"目的: {dst}")
        print("（視資料量大小，複製可能需要一些時間）")
        print("=" * 60)

        shutil.copytree(dataset_root, dst)
        return dst
        
    def calculate_iou(self, box1, box2):
        """計算 IoU"""
        b1_x1, b1_y1 = box1[0]-box1[2]/2, box1[1]-box1[3]/2
        b1_x2, b1_y2 = box1[0]+box1[2]/2, box1[1]+box1[3]/2
        b2_x1, b2_y1 = box2[0]-box2[2]/2, box2[1]-box2[3]/2
        b2_x2, b2_y2 = box2[0]+box2[2]/2, box2[1]+box2[3]/2

        inter_x1 = max(b1_x1, b2_x1)
        inter_y1 = max(b1_y1, b2_y1)
        inter_x2 = min(b1_x2, b2_x2)
        inter_y2 = min(b1_y2, b2_y2)

        if inter_x2 < inter_x1 or inter_y2 < inter_y1: 
            return 0.0

        inter_area = (inter_x2-inter_x1)*(inter_y2-inter_y1)
        union_area = (box1[2]*box1[3]) + (box2[2]*box2[3]) - inter_area
        
        return inter_area/union_area if union_area > 0 else 0.0

    def read_GT(self, lbl_path):
        """讀取 GT 標註"""
        gt_boxes = []
        if lbl_path.exists():
            with open(lbl_path, "r", encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    try:
                        parts = list(map(float, line.split()))
                        if len(parts) >= 5:
                            # w, h = parts[3], parts[4]
                            # if w < 0.01 or h < 0.01: 
                            #     continue # 過濾髒數據
                            gt_boxes.append({
                                "cls": int(parts[0]), 
                                "box": parts[1:5], 
                                "keypoints": parts[5:],
                                "matched": False
                            })
                    except: continue
        return gt_boxes
    
    def match_pred_to_gt(self, pred_data, gt_data):
        """匹配邏輯:
        - 使用所有關鍵點計算加權距離。
        - 引入 IoU 閾值過濾候選 GT。
        - 使用匈牙利算法進行全局最佳匹配。
        """
        # 邊界情況：沒有 pred 或沒有 GT 時，直接標記未匹配即可
        if not pred_data or not gt_data:
            for pred in pred_data:
                pred['matched_gt'] = None
                pred['iou'] = 0.0
            return

        # 初始化匹配成本矩陣
        cost_matrix = []
        for pred in pred_data:
            if not pred['keypoints'] or len(pred['keypoints']) < 2:
                cost_matrix.append([float('inf')] * len(gt_data))
                continue

            # 計算所有關鍵點的加權平均距離
            kps = pred['keypoints']
            pred_center = np.mean(np.array(kps).reshape(-1, 3)[:, :2], axis=0)  # 平均所有關鍵點的 x, y

            row = []
            for gt in gt_data:
                gt_box = gt['box']
                x_min = gt_box[0] - gt_box[2] / 2
                x_max = gt_box[0] + gt_box[2] / 2
                y_min = gt_box[1] - gt_box[3] / 2
                y_max = gt_box[1] + gt_box[3] / 2

                # 如果預測框的中心點不在 GT 框內，設置高成本
                if not (x_min <= pred_center[0] <= x_max and y_min <= pred_center[1] <= y_max):
                    row.append(float('inf'))
                    continue

                # 計算 IoU 作為初步篩選條件
                iou = self.calculate_iou(pred['box'], gt_box)
                if iou < 0.1:  # IoU 閾值
                    row.append(float('inf'))
                    continue

                # 計算加權距離作為成本
                gt_center = np.array([gt_box[0], gt_box[1]])
                dist = np.linalg.norm(pred_center - gt_center)
                row.append(dist)

            cost_matrix.append(row)

        # 使用匈牙利算法進行全局最佳匹配
        cost_matrix = np.array(cost_matrix)
        pred_indices, gt_indices = linear_sum_assignment(cost_matrix)
        # 應用匹配結果
        for pred_idx, gt_idx in zip(pred_indices, gt_indices):
            if cost_matrix[pred_idx, gt_idx] == float('inf'):
                pred_data[pred_idx]['matched_gt'] = None
                pred_data[pred_idx]['iou'] = 0.0
            else:
                pred_data[pred_idx]['matched_gt'] = gt_data[gt_idx]
                pred_data[pred_idx]['iou'] = self.calculate_iou(pred_data[pred_idx]['box'], gt_data[gt_idx]['box'])
                gt_data[gt_idx]['matched'] = True

        # 未匹配的預測框設置為無匹配
        for i, pred in enumerate(pred_data):
            if i not in pred_indices:
                pred['matched_gt'] = None
                pred['iou'] = 0.0

    def _move_pair(self, img_src: Path, lbl_src: Path, img_dst_dir: Path, lbl_dst_dir: Path):
        """移動單一樣本的 image/label（label 不存在就略過）。"""
        img_dst_dir.mkdir(parents=True, exist_ok=True)
        lbl_dst_dir.mkdir(parents=True, exist_ok=True)

        img_dst = img_dst_dir / img_src.name
        if img_dst.exists():
            raise RuntimeError(f"目的地已存在同名圖片，無法移動: {img_dst}")
        shutil.move(str(img_src), str(img_dst))

        if lbl_src.exists():
            lbl_dst = lbl_dst_dir / lbl_src.name
            if lbl_dst.exists():
                raise RuntimeError(f"目的地已存在同名標註，無法移動: {lbl_dst}")
            shutil.move(str(lbl_src), str(lbl_dst))

    def swap_hard_samples_to_train(self, hard_samples, root_dir: Path, source_split: str):
        """把 hard samples 從 source_split 移到 train，並從 train 等量移回 source_split 以保持張數。"""
        if not hard_samples:
            return
        if source_split == 'train':
            print("move=True 但 split=train：不進行交換移動（train 無法再移到 train）。")
            return

        source_img_dir = root_dir / source_split / 'images'
        source_lbl_dir = root_dir / source_split / 'labels'
        train_img_dir = root_dir / 'train' / 'images'
        train_lbl_dir = root_dir / 'train' / 'labels'

        if not train_img_dir.exists():
            raise FileNotFoundError(f"找不到 train 圖片資料夾: {train_img_dir}")

        n = len(hard_samples)

        # 只挑不會和 source_split 現有檔名衝突的 train 樣本
        source_names = {p.name for p in source_img_dir.glob('*') if p.is_file()}
        img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
        train_candidates = [p for p in train_img_dir.glob('*') if p.is_file() and p.suffix.lower() in img_exts and p.name not in source_names]

        if len(train_candidates) < n:
            raise RuntimeError(
                f"train 可交換的樣本不足：需要 {n} 張，但只找到 {len(train_candidates)} 張（已排除與 {source_split} 同名衝突的檔案）。"
            )

        swap_out = random.sample(train_candidates, n)

        # 先把 train → source_split（避免 source_split 之後搬走 hard samples 時，期間同名衝突）
        for img_path in swap_out:
            lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
            self._move_pair(img_path, lbl_path, source_img_dir, source_lbl_dir)

        # 再把 source_split 的 hard samples → train
        for sample in hard_samples:
            img_path = sample['img_path']
            lbl_path = sample['lbl_path']
            if not img_path.exists():
                raise FileNotFoundError(f"要移動的 hard sample 圖片不存在: {img_path}")
            # lbl 可能不存在（例如背景圖），_move_pair 會自動略過
            self._move_pair(img_path, lbl_path, train_img_dir, train_lbl_dir)

        print(f"move=True：已將 {n} 張 hard samples 從 {source_split} 移至 train，並從 train 等量移回 {source_split} 以維持張數。")
    
    def draw_boxes(self, img, boxes, color=(255,0,0), show_info=True, is_pred=False):
        """在圖片上繪製框和信息 (for debug)"""
        h, w = img.shape[:2]
        for b in boxes:
            x1 = int((b['box'][0] - b['box'][2]/2) * w)
            y1 = int((b['box'][1] - b['box'][3]/2) * h)
            x2 = int((b['box'][0] + b['box'][2]/2) * w)
            y2 = int((b['box'][1] + b['box'][3]/2) * h)
            cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
            
            if show_info:
                # 顯示類別和置信度
                label_parts = []
                if 'cls' in b:
                    label_parts.append(f"cls:{b['cls']}")
                if 'conf' in b:
                    label_parts.append(f"conf:{b['conf']:.2f}")
                
                # 添加原因（如果有）
                if 'reason' in b and b['reason'] != 'TP':
                    label_parts.append(f"[{b['reason']}]")
                
                if label_parts:
                    label = " ".join(label_parts)
                    # 文字背景
                    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(img, (x1, y1-text_h-8), (x1+text_w+4, y1), color, -1)
                    cv2.putText(img, label, (x1+2, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                
                # 繪製關鍵點
                if 'keypoints' in b and b['keypoints']:
                    kps = b['keypoints']
                    for i in range(0, len(kps), 3):
                        if i+2 < len(kps):
                            kp_x = int(kps[i] * w)
                            kp_y = int(kps[i+1] * h)
                            # 第二個關鍵點（中點）用特定顏色，其餘用原色
                            if i == 3:
                                kp_color = (255, 255, 0) if is_pred else (255, 0, 255)  # pred:青色, gt:紫色
                            else:
                                kp_color = color
                            cv2.circle(img, (kp_x, kp_y), 3, kp_color, -1)
        return img
    
    def classify_results(self, pred_data=[], gt_data=[], conf_thresh=0.25, iou_thresh=0.5):
        """根據預測結果與 GT 進行分類:
        對每個 pred:
            if pred 沒匹配到 GT: → FP (誤報)
            elif pred_cls != gt_cls: → FP (類別錯誤)
            elif matched but IOU < iou_thresh: → FP (定位不準)
            elif matched and pred_cls == gt_cls and conf < conf_thresh: → LowConf
        對每個 GT:
            if GT 沒匹配到任何 pred: → FN (漏檢)
        返回這張圖片的主要問題類別（優先級：FN > FP > LowConf）
        """
        self.match_pred_to_gt(pred_data, gt_data)
        
        categories = []
        
        # 檢查每個預測
        for pred in pred_data:
            if pred['matched_gt'] is None:
                categories.append('FP')
                pred['reason'] = 'No GT matched'  # 沒匹配到 GT
            elif pred['cls'] != pred['matched_gt']['cls']:
                categories.append('FP')
                pred['reason'] = f"Cls err (pred:{pred['cls']} gt:{pred['matched_gt']['cls']})"  # 類別錯誤
            elif pred['iou'] < iou_thresh:
                categories.append('FP')
                pred['reason'] = f"Low IoU ({pred['iou']:.2f}<{iou_thresh})"  # IOU 太低
            elif pred['conf'] < conf_thresh:
                categories.append('LowConf')
                pred['reason'] = f"Low conf ({pred['conf']:.2f}<{conf_thresh})"  # 置信度太低
            else:
                pred['reason'] = 'TP'  # 正常的 TP
        
        # 檢查每個 GT 是否有漏檢
        for gt in gt_data:
            if not gt['matched']:
                categories.append('FN')  # GT 沒匹配到任何 pred
        
        # 決定這張圖片的主要類別（優先級：FN > FP > LowConf）
        if 'FN' in categories:
            return 'FN'
        elif 'FP' in categories:
            return 'FP'
        elif 'LowConf' in categories:
            return 'LowConf'
        else:
            return None  # 沒有問題，不需要分類


    def main(self):
        root_dir = Path(self.params['dataset_root'])
        split = self.params['split']

        # move=True 時，一律在 working copy 上操作，避免改動原始 dataset
        working_root_dir = root_dir
        if self.params.get('move', False) and self.params.get('work_on_copy', True):
            working_root_dir = self._create_working_dataset_copy(root_dir)

        img_dir = Path(working_root_dir / split / 'images')
        lbl_dir = Path(working_root_dir / split / 'labels')

        if not img_dir.exists():
            raise FileNotFoundError(f"找不到圖片資料夾: {img_dir}")
                    
        base_out = Path("data/classified_hard_samples")
        categories_all = ["FP", "FN", "LowConf"]
        dirs = {c: base_out / c for c in categories_all}
        for p in dirs.values():
            (p / "images").mkdir(parents=True, exist_ok=True)
            (p / "labels").mkdir(parents=True, exist_ok=True)
            
        stats = {c: 0 for c in categories_all}
      
        # YOLO 推論
        print(f"\n開始處理 {split} 資料集...")
        print(f"模型: {self.params['model_path']}")
        print(f"置信度閾值: {self.params['conf_thresh']}, IoU閾值: {self.params['iou_thresh']}")
        print(f"move: {bool(self.params.get('move', False))}")
        if working_root_dir != root_dir:
            print(f"working dataset: {working_root_dir}")
        print("="*60)
        
        model = YOLO(self.params['model_path'])
        results = model.predict(source=img_dir, stream=True, conf=0.1, iou=0.6, verbose=False)  # 先用低閾值獲取更多預測，後續再分類
        
        processed = 0
        hard_samples = []  # 收集要移動的 hard samples（等全部處理完再移動）
        for result in results:
            processed += 1
            img_path = Path(result.path)
            stem = img_path.stem
            lbl_path = Path(lbl_dir / f"{stem}.txt")

            # 1. 讀取 GT
            # -----------------------------------------------------------
            gt_data = self.read_GT(lbl_path)
            # -----------------------------------------------------------
            try:
                # 2. 讀取 Preds
                # -----------------------------------------------------------
                pred_data = []
                if result.boxes is not None and len(result.boxes) > 0:
                    for conf, cls_id, box, kp in zip(result.boxes.conf.tolist(),
                                                result.boxes.cls.tolist(),
                                                result.boxes.xywhn.tolist(),
                                                result.keypoints.xyn.tolist()):
                        # YOLO keypoints 格式: [[x, y], [x, y], ...] 或 [[x, y, conf], [x, y, conf], ...]
                        # 需要展平為 [x, y, conf, x, y, conf, ...] 格式以匹配 GT
                        kp_flat = []
                        for point in kp:
                            if len(point) >= 2:
                                kp_flat.extend([point[0], point[1], point[2] if len(point) > 2 else 1.0])
                        pred_data.append({"conf": conf, "cls": int(cls_id), "box": box, "keypoints": kp_flat})
                    
            # -----------------------------------------------------------
            # 3. 分類樣本
            # -----------------------------------------------------------
                category = self.classify_results(pred_data, gt_data, self.params['conf_thresh'], self.params['iou_thresh'])
                
                if category:  # 只處理有問題的樣本
                    stats[category] += 1
                    hard_samples.append({
                        'img_path': img_path,
                        'lbl_path': lbl_path,
                        'category': category,
                    })
                    img = cv2.imread(str(img_path))
                    
                    if img is not None:
                        # 繪製 GT (綠色) 和 Pred (紅色)
                        img = self.draw_boxes(img, gt_data, color=(0,255,0), is_pred=False)
                        img = self.draw_boxes(img, pred_data, color=(0,0,255), is_pred=True)
                        
                        cv2.imwrite(str(dirs[category] / 'images' / img_path.name), img)
                        
                        # 複製標註檔案
                        if lbl_path.exists():
                            shutil.copy2(str(lbl_path), str(dirs[category] / 'labels' / lbl_path.name))
                                           
                    print(f"[{processed}] {img_path.name} → {category}")
                    
            except Exception as e:
                print(f"處理 {img_path.name} 時發生錯誤: {e}")
                continue

        # -----------------------------------------------------------
        # 4. (可選) 交換移動 hard samples
        # -----------------------------------------------------------
        if self.params.get('move', False):
            try:
                self.swap_hard_samples_to_train(hard_samples, root_dir=working_root_dir, source_split=split)
            except Exception as e:
                print(f"交換移動樣本時發生錯誤: {e}")
        
        # -----------------------------------------------------------
        # 5. 輸出統計結果
        # -----------------------------------------------------------
        cv2.destroyAllWindows()
        print("\n" + "="*60)
        print("處理完成！統計結果:")
        print("="*60)
        print(f"總處理圖片數: {processed}")
        for cat in categories_all:
            print(f"{cat:10s}: {stats[cat]:4d} 張")
        print("="*60)
        print(f"\n結果已保存至: {base_out}")
        # -----------------------------------------------------------
            
if __name__ == "__main__":
    # 測試用
    params = {
        'model_path': r'models\best.pt',
        'dataset_root': r'data\dataset',
        'split': 'valid',  # 要挖掘的資料集分割（例如 'train', 'valid', 'test'）
        'conf_thresh': 0.25,
        'iou_thresh': 0.5,
        'move': False,  # 是否將 hard samples 從 source_split 移到 train（並從 train 等量移回 source_split）
    }
    worker = MiningWorker(params)
    worker.main()