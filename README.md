# 殘差強化學習插入任務模擬：第一組程式碼

重現 Johannink et al., "Residual Reinforcement Learning for Robot Control" (ICRA 2019, arXiv:1812.03201) 的模擬實驗。

- **任務**：在 MuJoCo 中，Fetch 機械手臂夾著一塊積木，插進桌上兩塊直立積木之間的縫。
- **比較對象**：三種控制方式。
  - π_H：手工 P 控制器。
  - 純 RL：從零開始學的 TD3。
  - 殘差 RL：u = π_H(s) + 0.3·tanh(f_θ(s))。

報告中各圖對應的指令見第 4 節。

---

## 1. 檔案結構

```
residual_rl_group1_code/
├── README.md               本說明
├── requirements.txt        套件版本
├── residual_rl_insert.py   主程式：環境、π_H、殘差包裝、TD3、訓練與評估
├── run_parallel.py         平行跑論文 Fig. 2 / 4a / 4b / 4c 縮小版並畫圖
├── assets/                 MuJoCo 場景 XML（程式執行時自動產生）
├── scripts/
│   ├── _train_one.sh       跑單一訓練（被下面的 run_*.sh 呼叫）
│   ├── run_fig2.sh         Fig. 2：殘差 RL vs 純 RL，10 seeds × 50 萬步
│   ├── run_fig4c_beta.sh   Fig. 4c 加 β = 0.3 重跑
│   ├── run_diag.sh         E0 訓練穩定性診斷（burn-in、β）
│   ├── run_yaw.sh          Fig. 4a 延伸：z 軸旋轉 + z 轉動關節
│   ├── plot_fig2.py        畫 Fig. 2 學習曲線
│   ├── plot_fig4c_beta.py  畫 Fig. 4c β 重跑
│   ├── err_time.py         畫對位誤差與插入深度隨時間變化
│   ├── pih_zcurve.py       π_H 在 z 軸旋轉 r = 0–0.6 的成功率
│   ├── yawfixed.py         π_H 在固定 ±20°、±30° 旋轉下的成功率
│   └── plot_yaw.py         畫 z 軸旋轉相關圖
└── results_insert/         報告使用的實驗結果（JSON 與圖）
```

**results_insert/ 的子資料夾**

| 子資料夾 | 內容 |
|---|---|
| `scaled/` | Fig. 4a（y 軸版）、4b、4c，以及第一版 Fig. 2（3 seeds） |
| `fig2v2/` | Fig. 2 正式版（10 seeds × 50 萬步） |
| `fig4c_v2/` | Fig. 4c 加 β = 0.3 重跑 |
| `stageA_lambda.json`、`stageB/`、`stageB2/` | E0 診斷：λ 選擇、burn-in、β |
| `yaw_r0.6/`、`yaw_r0.6_beta0/` | z 軸延伸實驗 |
| `tune/`、`burnin_ab/`、`burnin_ab2/` | 前期調參（學習率、探索雜訊、burn-in） |
| `pih_zcurve.json` | π_H 在 z 軸旋轉下的成功率 |

**關於訓練好的模型（.zip）**
- 全部共約 580 MB，太大，所以沒有放進程式包。
- 只附兩個模型：
  - `scaled/residual_rot0.0_mu0.15_sigma0.05_seed2.zip`：給 `err_time.py` 使用。
  - `fig2v2/residual_rot0.0_mu0.012_sigma0.05_seed7.zip`：可以用來觀看示範。
- 其他模型可以用第 4 節的指令重新訓練，或另向本組索取。

---

## 2. 安裝環境

測試環境：Ubuntu Linux、Python 3.12.3、只用 CPU（不需要 GPU）。

```bash
cd residual_rl_group1_code
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

注意：
- **mujoco 必須低於 3.12**，所以 requirements.txt 固定為 3.11.0。新版會讓 gymnasium-robotics 1.4.2 在 `mujoco_utils.py` 出現 AssertionError。
- **torch 只需要 CPU 版**。如果 pip 預設下載 GPU 版，檔案很大，可以改用：
  `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu`
- **在沒有螢幕的伺服器上執行時**，先設定 `export MUJOCO_GL=egl`。
- **執行時出現 Adroit 相關的警告**，是 gymnasium-robotics 本身的訊息，可以忽略。

---

## 3. 快速開始

以下每段指令都是獨立的。

**(1) 檢查環境，約 5 秒**

```bash
python residual_rl_insert.py --exp check --n 20
```

會印出 π_H 在不同積木角度 r、控制偏差 μ、雜訊 σ 下的成功率與 return。沒有干擾時，π_H 成功率應為 1.00。

**(2) 開視窗觀看 π_H 插入，需要螢幕**

```bash
python residual_rl_insert.py --exp watch --mode hand --mu 0.15 --sigma 0.05 --episodes 3
```

μ = 0.15 時，可以看到 π_H 因為穩態誤差停在積木上方，插不進去。

**(3) 觀看訓練好的殘差 RL，需要螢幕**

```bash
python residual_rl_insert.py --exp watch --mode residual --mu 0.012 --sigma 0.05 \
    --model results_insert/fig2v2/residual_rot0.0_mu0.012_sigma0.05_seed7.zip
```

**(4) 跑一次很短的訓練，約 1 分鐘，確認流程正常**

```bash
python residual_rl_insert.py --exp train --mode residual --steps 3000 --eval_every 1000 \
    --burn_in 1000 --beta 0.3 --out results_insert/smoke
```

結束後，`results_insert/smoke/` 裡會有學習曲線 JSON 和模型 .zip。

---

## 4. 重現報告中的各圖

### 4.1 只重畫圖，用附上的 JSON，不需要重新訓練

```bash
python run_parallel.py --fig all --plot_only --out results_insert/scaled   # 圖 B2（Fig. 4c）、圖 B4（Fig. 4b）
python scripts/plot_fig2.py                                                 # 圖 B1（Fig. 2）
python scripts/err_time.py 0.15 results_insert/scaled                       # 圖 B3（誤差對時間）
python scripts/plot_fig4c_beta.py                                           # Fig. 4c 加 β 重跑（VI-C）
python scripts/pih_zcurve.py && python scripts/plot_yaw.py                  # z 軸旋轉（V-B 4）
python scripts/yawfixed.py                                                  # 固定 20° / 30° 測試（V-B 4）
```

說明：
- 每個繪圖腳本會先重新評估一次 π_H 的基準線，所以要跑幾十秒到幾分鐘。
- 圖會存回對應的 `results_insert/<子資料夾>/`。

### 4.2 從頭重新訓練

腳本會平行執行。同時跑幾個訓練由環境變數 `WORKERS` 控制，請依 CPU 核心數調整。已經完成的訓練（JSON 已存在）在 run_parallel.py 中會自動跳過；用 run_*.sh 重跑時，會覆蓋同名的結果。

下表的時間以 32 核 CPU 實測，有平行執行。

| 報告位置 | 對應論文 | 指令 | 規模 | 時間 |
|---|---|---|---|---|
| 圖 B2、B4、表 B1 | Fig. 4b、4c（及 4a 的 y 軸版） | `python run_parallel.py --fig all --workers 16` | 3 seeds，每點 5 萬步，λ = 0.2，不加 β | 約 50 分鐘 |
| 圖 B1 | Fig. 2 | `WORKERS=20 bash scripts/run_fig2.sh` | 殘差 RL、純 RL 各 10 seeds × 50 萬步 | 約 2.5 小時 |
| VI-C（E0） | 無（自加） | `bash scripts/run_diag.sh` | burn-in 0 / 2 萬步 × r 4 點 × 3 seeds × 30 萬步；β 0.1 / 1.0 × 3 seeds × 15 萬步 | 約 1.5 小時 |
| VI-C | Fig. 4c 加 β | `bash scripts/run_fig4c_beta.sh` | μ 5 點 × 3 seeds × 15 萬步 | 約 30 分鐘 |
| V-B 4 | Fig. 4a 延伸 | `bash scripts/run_yaw.sh` | β 0.3 / 0 × 3 seeds × 15 萬步 | 約 20 分鐘 |

訓練完成後，用 4.1 的繪圖指令畫圖。

---

## 5. 主程式參數（residual_rl_insert.py）

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--exp` | check | `check`：評估 π_H；`watch`：開視窗觀看；`train`：訓練 |
| `--mode` | hand | `hand`：只用 π_H；`rl`：純 RL；`residual`：殘差 RL |
| `--steps` | 50000 | 訓練步數（1 回合 = 50 步） |
| `--seed` | 0 | 隨機種子 |
| `--rot` | 0.0 | 直立積木初始旋轉範圍 r（rad），每回合從 U[−r, r] 抽樣 |
| `--rot_axis` | y | 旋轉軸：`y` 是傾倒方向，`z` 是在桌面上轉向 |
| `--yaw_joint` | 關閉 | 直立積木多加 z 轉動關節；觀測變成 23 維；reward 加 −w(\|φ_l\| + \|φ_r\|) |
| `--yaw_w` | 0.5 | 上述 z 角度懲罰的權重 w |
| `--mu`、`--sigma` | 0、0 | 控制雜訊 u′ = u + N(μ, σ²)（論文式 8），加在 x、y、z |
| `--lam` | 0.2 | 獎勵式 (6) 的傾斜懲罰 λ |
| `--res_scale` | 0.3 | 殘差上限：殘差 = res_scale · tanh(·) |
| `--actor_lr` | 1e-4 | actor 學習率（critic 為 1e-3） |
| `--expl_noise` | 0.1 | 探索雜訊標準差 |
| `--burn_in` | 0 | 前幾步只訓練 critic、不更新 actor |
| `--beta` | 0.0 | actor 懲罰 β‖z‖²（z 為 tanh 前的輸出），用來防止 actor 飽和 |
| `--eval_every` | 0 | 每幾步評估一次學習曲線（0 = 不記錄） |
| `--eval_n` | 10 | 學習曲線每點評估幾回合 |
| `--n` | 20 | 訓練結束後的最終評估回合數 |
| `--model` | 無 | `watch` 時要載入的模型 .zip |
| `--out` | results_insert | 輸出資料夾 |

其他固定設定寫在 `residual_rl_insert.py` 開頭的常數：

| 常數 | 值 | 意義 |
|---|---|---|
| `GAIN` | 10 | π_H 的增益 K |
| `ALIGN_OK`、`ALIGN_BAD` | 2 mm、10 mm | 下插門檻：水平誤差小於 2 mm 才完全下插，大於 10 mm 停在起始高度 |
| `HELD_HALF` | (0.015, 0.020, 0.040) m | 手上積木尺寸的一半，即 3 × 4 × 8 cm |
| `STAND_HALF` | (0.020, 0.040) m | 直立積木 x、y 尺寸的一半，即 4 × 8 cm |
| `CLEARANCE`、`GAP` | 4 mm、3.8 cm | 每側間隙；縫寬 = 手上積木寬 + 2 × 間隙 |
| `CHAMFER` | 1 cm | 直立積木內側頂角的斜角 |

TD3 的其他超參數：batch 256、網路 256×256（見 `make_td3()`）；γ = 0.99、τ = 0.005 等其餘設定為 stable-baselines3 預設值。

---

## 6. 輸出格式

每次訓練會輸出兩個檔案，檔名格式為 `<mode>_rot<r>_mu<μ>_sigma<σ>_seed<s>`。

**`.json`**：所有參數，加上以下欄位：

| 欄位 | 內容 |
|---|---|
| `curve` | 學習曲線，每一點是 `[步數, 成功率, 平均 return, 最大傾角]` |
| `final_success` | 訓練結束後的成功率（評估 `--n` 回合，關閉探索雜訊） |
| `final_return` | 訓練結束後的平均 return |
| `final_tilt` | 訓練結束後的平均最大傾角 |

**`.zip`**：stable-baselines3 的 TD3 模型，可以用 `TD3.load()` 載入，或用 `--exp watch --model` 觀看。

成功的定義：手上積木距目標 1.5 cm 以內，且兩塊直立積木傾角都小於 0.4 rad。

---

## 7. 與原論文的主要差異

| 項目 | 論文 | 本組 |
|---|---|---|
| 機器人 | Sawyer | Fetch（gymnasium-robotics） |
| 直立積木 | 靠接觸站在平台上 | 用關節支撐，加摩擦 |
| 殘差 | 無限制 | 0.3·tanh(·)，actor 最後一層初始為 0 |
| burn-in、β | 無 | 本組自加，見報告 IV-C 1 |
| Fig. 2 控制雜訊 | 無 | 加 μ = 0.012、σ = 0.05，讓 π_H 成功率降到約 0.4 |
| 尺寸、π_H 細節、成功條件 | 論文沒有給 | 本組自訂，數值見報告表 IV-2 |
