# SD7K 公開案例來源與授權說明

本專案之三組高解析度實拍展示案例（`data/phone/case1` 至 `case3`）取自 Li et al.（ICCV 2023）釋出之 SD7K 資料集（原始樣本編號依序為 `IMG_0868`、`IMG_2083` 與 `IMG_8323`）。

- 原始專案：https://github.com/CXH-Research/DocShadow-SD7K
- 資料集頁面：https://openxlab.org.cn/datasets/lkljty/ShadowDocument7K
- 授權條款：MIT License（完整條文見同目錄 `SD7K_MIT.txt`）

影像前處理與衍生輸出說明：
1. 原始輸入與無陰影參考照片皆依 EXIF 方向轉正並移除 EXIF 資訊後重新儲存為 JPEG，保留轉正後之原始像素尺寸。
2. `assets/cases_overview.png`、`assets/cases_zoom_comparison.png` 與 `assets/shadow_map_comparison.png` 為依各方法推論結果與 `configs/cases.yaml` 固定裁切座標排版而成之視覺比較圖。

引用文獻：
Li, Z., Chen, X., Pun, C.-M., & Cun, X. (2023). High-Resolution Document Shadow Removal via A Large-Scale Real-World Dataset and A Frequency-Aware Shadow Erasing Net. *ICCV 2023*. https://arxiv.org/abs/2308.14221
