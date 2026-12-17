# 資料探勘 E 組

以 OASIS 資料進行資料探勘分析，內容包含早期辨識、nWBV 迴歸與受試者分群三個議題。

## 檔案結構

```
oasis_dm_project/
├── README.md                       # 專案說明
├── requirements.txt                # 套件版本
├── config.yaml                     # 路徑、隨機種子、切分比例等設定
├── .gitignore
│
├── data/
│   ├── raw/                        # 原始 CSV（唯讀）
│   ├── interim/                    # 中間產物
│   └── processed/                  # 建模用資料
│
├── notebooks/                      # 依編號執行
│   ├── 00_setup_check.ipynb        # 環境與資料檢查
│   ├── 01_eda.ipynb                # 探索性分析
│   ├── 02_preprocessing.ipynb      # 前處理與受試者切分
│   ├── 03_q1_early_detection.ipynb # 議題 1：早期辨識
│   ├── 04_q2_nwbv_regression.ipynb # 議題 2：nWBV 迴歸
│   ├── 05_q3_clustering.ipynb      # 議題 3：受試者分群
│   └── 06_summary.ipynb            # 結果彙整
│
├── src/                            # 共用函式模組
│   ├── config.py
│   ├── io_utils.py
│   ├── eda_utils.py
│   ├── preprocessing.py
│   ├── validation.py
│   ├── models_q1.py
│   ├── models_q2.py
│   ├── models_q3.py
│   └── plotting.py
│
├── outputs/                        # 程式輸出
│   ├── 01_eda/
│   ├── 02_preprocessing/
│   ├── 03_models/                  # q1 / q2 / q3
│   ├── 04_validation/              # q1 / q2 / q3
│   ├── 05_summary/
│   └── 06_reproducibility/
│
├── reports/
│   ├── figures/                    # 報告用圖表
│   ├── tables/                     # 報告用表格
│   └── final_report/               # 書面報告與簡報
│
├── logs/                           # 執行紀錄
└── tests/                          # 函式測試
```

## 執行順序

請依序執行:
00 → 01 → 02 → 03 / 04 / 05 → 06

## 執行環境

- Python 3.10 以上
- Jupyter Notebook
- 安裝套件：`pip install -r requirements.txt`
