## Mining（Hard Sample Mining for YOLO Keypoint/Detection）

此專案用於「挖掘困難樣本（Hard Samples）」：對指定資料集 split（train/valid/test）進行 YOLO 推論，並根據 GT 標註比對預測結果，把有問題的樣本分成：

- **FN**：漏檢（GT 沒有任何預測匹配）
- **FP**：誤報（沒匹配到 GT / 類別錯誤 / IoU 太低）
- **LowConf**：匹配正確但信心分數過低

輸出會包含：
- 以 **GT（綠框）** 與 **Pred（紅框）** 疊圖的「可視化圖片」
- 原始 label（若存在）會被複製到對應資料夾

---

### 目錄用途說明

- `data/dataset/`：**輸入資料集**（YOLO 格式），每個 split 需要 `images/` 與 `labels/`。
- `models/`：放 YOLO 權重（例如 `best.pt`）。
- `src/miningWorker.py`：主要挖掘流程（推論、比對、分類、輸出）。
- `data/classified_hard_samples/`：**輸出資料夾**，依 `FN / FP / LowConf` 分流。

---

## 使用方式

目前專案入口為 `src/miningWorker.py`，透過修改檔案最下方的 `params` 來設定執行參數。

1) 設定參數（`src/miningWorker.py` 最下方）：

- `model_path`：權重路徑（例：`models\\best.pt`）
- `dataset_root`：資料集根目錄（例：`data\\dataset`）
- `split`：要挖掘的 split（`train` / `valid` / `test`）
- `conf_thresh`：LowConf 門檻（預設 0.25）
- `iou_thresh`：判定定位不準（FP）的 IoU 門檻（預設 0.5）
- `move`：是否把挖到的 hard samples「交換」進 train（見下方注意事項）

2) 執行：

```bash
python src/miningWorker.py
```

3) 輸出結果：

- 疊圖輸出與 label 複製：`data/classified_hard_samples/<FN|FP|LowConf>/{images,labels}/`
- 終端機會印出每張圖片的分類與統計結果

---

## 分類邏輯（簡述）

對每張圖：

1) 讀取 GT（YOLO label `.txt`）
2) YOLO 推論取得 boxes/keypoints
3) Pred 與 GT 匹配：
	- 先用「預測 keypoints 的平均中心點需落在 GT box 內」與 IoU 閾值（程式內部候選過濾 IoU >= 0.1）篩選
	- 再用匈牙利算法（Hungarian / `linear_sum_assignment`）做全域最佳匹配
4) 分類規則（優先級：`FN > FP > LowConf`）：
	- **FN**：存在未被任何 pred 匹配的 GT
	- **FP**：pred 沒匹配到 GT / 類別錯誤 / matched 但 IoU < `iou_thresh`
	- **LowConf**：matched 且類別正確、IoU 合格，但 conf < `conf_thresh`

---

## `move=True` 注意事項（預設不改動原始資料集）

當 `move=True`：

- 程式會先把 `dataset_root` **完整複製**成一份 working copy（例如 `data/dataset_working` 或 `data/dataset_working_1`）
- 後續推論與「交換移動」都只會在 **working copy** 上進行，原始 `dataset_root` 不會被改動

- 會把本次挖到的 hard samples 從 `split` 移動到 `train`
- 同時從 `train` 隨機挑選「等量」樣本移回 `split`，以維持該 split 的張數
- 若 `split=train`，程式會跳過交換移動

補充：

- working copy 的建立會花時間與磁碟空間（依資料集大小而定）
- 若檔名衝突或 train 可交換樣本不足，會直接拋錯
- 如需強制沿用舊行為（直接動原始資料集），可在 `params` 設定 `work_on_copy=False`（不建議）

