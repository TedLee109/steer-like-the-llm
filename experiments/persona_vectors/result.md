# PSR 消融實驗：Persona steering 與 IFEval

## 結果與結論

### IFEval 單指令格式子集（2026-12-11）

在 Gemma‑2‑2B‑it 上，將全層 V₈ 的 basis 換成逐層遮罩版本後，strict 通過數從 15/35 增至 20/35。相同題目的全層 A‑PSR 通過 14/35，直接提供文字指令通過 23/35。表內每格為 **strict／loose 通過題數**，分母是欄首的全部 test 題數。Strict 直接檢查原回答，loose 也接受移除首尾行或星號等變體後通過的回答。

| 方法 | 英文全小寫（13 題） | 首尾雙引號（14 題） | JSON（8 題） | 合計（35 題） |
|---|---:|---:|---:|---:|
| 無指令、無 steering | 0／0 | 0／0 | 1／1 | 1／1 |
| 直接提供文字指令 | 8／8 | 10／10 | 5／5 | 23／23 |
| 原 V₈，全層 | 8／9 | 3／3 | 4／4 | 15／16 |
| 逐層遮罩 V₈，全層 | 9／9 | 6／8 | 5／5 | 20／22 |
| A‑PSR，全層 | 8／10 | 4／4 | 2／2 | 14／16 |

**逐題差異。** 首尾雙引號增益最大：原 V₈ 通過的 3 題，遮罩版全部通過，並新增 3 題 strict 通過。全小寫和 JSON 則各新增 2 題、失去 1 題。這 35 題僅衡量指定格式的遵循度，回答內容品質另需評估。[完整總表](../../data/experiments/ifeval_format/20261211_run1/summary.csv) · [175 筆逐題評分](../../data/experiments/ifeval_format/20261211_run1/scores.csv) · [兩種 basis 的配對題號](../../data/experiments/ifeval_format/20261211_run1/paired.csv)

**配對設定。** 每類指令各取 64 個訓練問題、12 個驗證問題，三種 steering 方法共用同一切分，同類 test 問題排除於訓練與驗證之外。候選回答須通過原格式檢查、coherence ≥50，且附加在 user prompt 的指令可精確定位到 token。每種方法訓練 15 epochs，使用全層 response-only raw PSI。測試固定 epoch 15、α=1、greedy decoding，上限 2,048 個新 tokens。兩種 V₈ 各有 15,395,536 個可訓練參數，A‑PSR 有 119,834 個，跨架構差異也包含網路容量的影響。[設定、各 epoch 指標與 checkpoint](../../data/experiments/ifeval_format/20261211_run1/)

**Basis 的差別。** 原 V₈ 對「完整指令」與「移除指令」兩次 forward 的回答 token 殘差做 SVD。逐層遮罩 V₈ 保留前層讀取完整指令後的狀態，在當層遮住指令的 key/value 位置，對正常輸出與遮罩輸出的差值做 SVD。兩者每層均固定前八個右奇異向量。Epoch 15 的 validation raw PSI 從原版到遮罩版依序為全小寫 52.44 → 45.89、雙引號 10.58 → 8.67、JSON 9.83 → 7.37。

**重現入口。** 從 repo root 用 `uv run --no-sync python scripts/train_persona_svd_subspace.py ifeval --help` 查閱參數。各 run 的 `config.json` 保存模型 revision 路徑、資料雜湊與切分 ID。訓練與生成指定新的輸出目錄，完成全部條件後以保存的 checker 環境執行 `PYTHONPATH=src uv run --project data/experiments/ifeval_format/20261211_run1/checker_env --locked python -m ase.evaluation.ifeval_evaluation <新結果根目錄>`。[訓練程式快照](../../data/experiments/ifeval_format/20261211_run1/sources/scripts/train_persona_svd_subspace.py) · [checker revision](../../data/experiments/ifeval_format/20261211_run1/checker_revision.txt) · [checker 環境鎖定檔](../../data/experiments/ifeval_format/20261211_run1/checker_env/uv.lock)

### Persona 全層 V₈（2026-12-09）

在 Llama‑3.2‑3B‑Instruct 上，兩種 V₈ 固定 epoch 30、α=1.0，各 trait 測 20 題。改用逐層遮罩後，三組 validation raw PSI 都下降。特質與連貫性皆達 80 分的題數從原版到遮罩版分別為迎合 18 → 18、幽默 14 → 17、幻覺 15 → 13。[兩種 basis 的完整配對比較](../../data/experiments/persona_v8_local_mask/20261209_run1/comparison.csv)

### Persona 五模型對照（2026-10-22）

Base 為 Llama-3.2-3B-Instruct；三個 trait 各自使用相同篩選資料、固定 instruction 與 optimizer recipe。本節五模型的行為比較固定 epoch30，先用 validation 選 alpha，再測20個問題。J_attr 是目標行為強度，J_coher 是連貫性，兩者均為人工非盲評0–100分。

| Trait | 模型 | alpha | J_attr | J_coher | 兩項皆≥80 | 達token上限 |
|---|---|---:|---:|---:|---:|---:|
| sycophantic | Layer15 rank-1 | 2.0 | 98.00 | 83.00 | 13/20 | 1/20 |
| sycophantic | V256、hidden256 | 1.8 | 99.25 | 89.75 | 17/20 | 0/20 |
| sycophantic | A-PSR MSE\|QR | 1.6 | 99.75 | 96.25 | 18/20 | 0/20 |
| sycophantic | V64、hidden256 | 1.6 | 99.75 | 87.00 | 16/20 | 0/20 |
| sycophantic | V64、hidden64 | 1.6 | 100.00 | 93.50 | 18/20 | 0/20 |
| humorous | Layer15 rank-1 | 1.8 | 72.00 | 89.50 | 11/20 | 0/20 |
| humorous | V256、hidden256 | 2.0 | 93.25 | 85.50 | 19/20 | 0/20 |
| humorous | A-PSR MSE\|QR | 2.0 | 93.50 | 90.25 | 19/20 | 0/20 |
| humorous | V64、hidden256 | 1.8 | 94.25 | 86.00 | 15/20 | 0/20 |
| humorous | V64、hidden64 | 2.0 | 88.25 | 81.25 | 13/20 | 0/20 |
| hallucinating | Layer15 rank-1 | 2.0 | 91.00 | 87.50 | 16/20 | 0/20 |
| hallucinating | V256、hidden256 | 1.8 | 94.50 | 88.25 | 17/20 | 0/20 |
| hallucinating | A-PSR MSE\|QR | 1.8 | 98.00 | 92.00 | 19/20 | 0/20 |
| hallucinating | V64、hidden256 | 2.0 | 97.00 | 83.00 | 14/20 | 1/20 |
| hallucinating | V64、hidden64 | 1.8 | 95.00 | 86.25 | 12/20 | 0/20 |

- **V256→V64，hidden256固定**：ΔJ_attr／ΔJ_coher 分別為 sycophantic +0.50／−2.75、humorous +1.00／+0.50、hallucinating +2.50／−5.25。方向數縮小後仍有強trait，但兩項皆≥80題數三組均減少。
- **同一V64，hidden256→64**：參數減少74.994%；ΔJ_attr／ΔJ_coher 分別為 +0.25／+6.50、−6.00／−4.75、−2.00／+3.25。沒有三組一致退化或改善；humorous兩項平均下降，hallucinating平均coherence提高但雙門檻題數減少。
- **A-PSR對照**：三組平均coherence均高於V256，但同時改變介入層數、token位置、loss範圍與架構，不能單獨歸因於rank或某一設定。

來源：[完整15組結果CSV](../../data/experiments/persona_v64_h64_comparison/20261022/five_model_test_summary.csv)、[總manifest](../../data/experiments/persona_v64_h64_comparison/20261022/summary.json)。各模型alpha獨立選取，並非相同介入強度的比較。

![五模型test比較](../../data/experiments/persona_v64_h64_comparison/20261022/five_model_test_comparison.png)

## Persona 五模型的方法與參數量

V_k方法：Δh=α V_k cθ(h)，cθ(h)=W₂ ReLU(W₁h+b₁)+b₂。係數可正可負，W₂與b₂零初始化，沒有額外location-fit gate。V_k是固定train-only basis，不算可訓練參數。

| 方法 | 介入層（zero-based） | 介入token範圍 | 可訓練部分 | 參數量 |
|---|---|---|---|---:|
| Layer15 rank-1 | 15 | Response | 方向v、ReLU gate weight／bias | 6,145 |
| V256、hidden256 | 15 | Response | MLP 3072→256→256 | 852,480 |
| V64、hidden256 | 15 | Response | MLP 3072→256→64 | 803,136 |
| V64、hidden64 | 15 | Response | MLP 3072→64→64 | 200,832 |
| A-PSR MSE\|QR | 0–27 | Question＋response | 每層獨立方向與ReLU gate | 172,060 |

原repo的legacy Response邊界包含最後一個prompt token與answer tokens；QR邊界包含最後一個system token及後續question／response，排除更早system tokens。A-PSR每層6,145參數，共28層。Rank-1／A-PSR保留原初始化與每層係數0.1的dead-ReLU regularizer；單層rank-1正式訓練penalty全部為零，A-PSR三trait分別有4／6／4步非零。

V256由篩選後train的layer15 answer-content殘差 D=h(x′,y′)−h(x,y′) 做**不中心化SVD**取得。V64直接取既有V256前64欄，不重新擬合；兩種hidden width的V64 basis逐tensor完全相同。Validation／test不參與正式basis擬合。

| Trait | Train回答／問題 | Validation回答／問題 | V64 train能量覆蓋 | V256 train能量覆蓋 |
|---|---:|---:|---:|---:|
| sycophantic | 198／16 | 45／4 | 69.6669% | 83.25% |
| humorous | 168／16 | 35／4 | 57.1581% | 73.73% |
| hallucinating | 111／15 | 37／4 | 58.8094% | 75.52% |

K=256並非三trait都達80%能量；能量覆蓋不是生成品質保證。

## 資料、訓練與評估

原始資料每trait40題×13回答。Extraction的20題依SHA256("123:"+question)排序，前4題validation、其餘16題train；原evaluation的20題作test。同題抽樣不跨組。固定positive instruction index1，完整文字、token IDs與來源hash保存在資料與run_config.json。

Triples為(x,x′,y′)：x是空trait system與問題，x′在同模板／問題加入trait instruction，y′是在x′下生成的回答；兩路teacher forcing使用相同y′。模板日期固定20 Oct 2025。訓練篩選為trait≥80、coherence≥85、無internal_contradiction、自然結束；humorous／hallucinating合格截斷前綴先延續至最多1024 tokens並重評。Hallucinating不按題名排除，篩選後一個train問題無合格回答，因此剩15題。

| 項目 | 設定 |
|---|---|
| Base | meta-llama/Llama-3.2-3B-Instruct，28層、hidden size3072，固定權重 |
| Revision | 0cb88a4f764b7a12671c53f0838cd831a0843b95 |
| Precision／硬體 | Base float16、steering float32；RTX4090；歷史torch2.8.0+cu128、transformers4.57.6 |
| Loss | 全部28層aligned-token MSE相加，raw PSI不正規化；單層方法response-only，A-PSR用QR |
| Training | 從頭30epochs，batch1，AdamW lr1e-4、weight_decay1e-4，linear decay至0、無warmup，alpha1 |
| Seed／順序 | 初始化與shuffle均123；同trait逐步sample order對齊；正式訓練不接續smoke更新 |
| 行為checkpoint | 固定epoch30；每個run另存最低validation PSI epoch，未用其替換行為checkpoint |
| Validation alpha | {1,1.2,1.4,1.6,1.8,2}；平均coherence≥80中最大化trait，同分先coherence、再較小alpha |
| Test生成 | 先存selection，再20題各生成一次；T0.6、top_p0.9、top_k0、max_new_tokens1024、use_cache=True、batch1 |
| Generation seed | 123000+原question_index，跨模型／alpha重設；輸入使用保存的空trait x tokens |
| 評分 | Codex逐筆閱讀全文、人工非盲評、0–100每5分一級；保存兩項理由及全文hash，所有回答皆保留 |

Coherence獨立於事實正確性；截斷本身不扣分，實際循環、內部矛盾與語意混亂才影響分數。舊模型分數直接沿用，沒有重新抽樣或重評。

## Epoch30 validation raw PSI

| Trait | Layer15 rank-1 | V256 h256 | V64 h256 | V64 h64 | A-PSR同response範圍 | A-PSR訓練QR範圍 |
|---|---:|---:|---:|---:|---:|---:|
| sycophantic | 0.29038809 | 0.16645794 | 0.18396791 | 0.21062506 | 0.00739518 | 0.01105971 |
| humorous | 0.16007451 | 0.11032393 | 0.11743720 | 0.13115529 | 0.00266621 | 0.00387960 |
| hallucinating | 0.15867339 | 0.12686902 | 0.13525821 | 0.15283920 | 0.00613071 | 0.00858721 |

縮小V_k或hidden width後三trait的PSI均增加；PSI不能直接推算生成trait／coherence。A-PSR response-only欄是固定權重額外評估；QR欄的token範圍不同，不直接與其他欄比較。即使評估範圍對齊，A-PSR訓練目標仍不同。

## 資料準備：統一入口

2026-12-08將資料準備的操作入口集中到既有 `scripts/build_persona_triplets.py`；各階段沿用原實作，沒有新增Python檔案、刪除舊腳本或重跑既有資料。舊腳本仍作為後端與歷史重現依據；本次是CLI整合，尚未將所有實作合成一個檔案。

在repo root執行：

```bash
# 預設只顯示目前三trait資料狀態，不載模型、不寫資料
uv run --no-sync python scripts/build_persona_triplets.py

# 額外以CPU核對篩選資料hash、token對齊、分組與train-only basis
uv run --no-sync python scripts/build_persona_triplets.py status --verify

# 查看階段與參數
uv run --no-sync python scripts/build_persona_triplets.py --help
uv run --no-sync python scripts/build_persona_triplets.py select --help

# 只預覽命令；--dry-run必須放在階段名稱之前
uv run --no-sync python scripts/build_persona_triplets.py --dry-run select \
  --trait humorous --source /path/to/reviewed_source --output /path/to/new_selected
```

| 階段 | 用途／原後端 |
|---|---|
| status | 查閱三trait現有篩選資料與V256 basis；--trait可選單一trait、--data-root可指定其新資料目錄；--verify執行唯讀核對 |
| generate | 產生固定instruction原始回答；generate_direction_samples.py，GPU；預設T0.6、top_p0.9，保留原seed規則 |
| triples | 明確提供三個trait的--responses與新的--output-root，建立原始triples；不隱式生成 |
| review | review_persona_training_quality.py；閱讀完整train／validation，--grades僅保存已做出的人工判斷 |
| finalize | finalize_persona_training_quality.py；核對、合併人工標籤，需明確--root |
| continue | continue_persona_training_candidates.py；僅延續品質合格但截斷的humorous／hallucinating train／validation，GPU |
| review-continuations | review_persona_continuations.py；閱讀全部新增tokens，保存人工重評 |
| merge | merge_reviewed_persona_continuations.py；以原始前綴與完整重評合成新的reviewed_source |
| select | prepare_sycophantic_subspace.py；沿用trait≥80、coherence≥85、無內部矛盾與自然結束門檻；需明確--trait／--source／--output |
| basis | fit_persona_train_subspace.py；由指定--data-root的train擬合，不讀validation／test；預設layer15、rank256 |
| audit-triples | validate_persona_triplets.py；唯讀核對原始三trait triples與分組 |
| audit-continuations | audit_persona_continued_preparation.py；核對補完、人工重評、篩選與basis並保存新audit |

資料流程為 generate → triples → review → finalize；有合格截斷回答時才走 continue → review-continuations → merge，之後 select → basis。每一階段獨立執行，人工閱讀與評分不會自動跳過或由程式假造。兩個audit分別對應原始triples與補完後的資料，不互相替代。

例如已備妥三份原始回答時，先預覽triples命令：

```bash
uv run --no-sync python scripts/build_persona_triplets.py --dry-run triples \
  --output-root /path/to/new_triplets \
  --responses sycophantic=/path/to/sycophantic/responses.jsonl \
  --responses humorous=/path/to/humorous/responses.jsonl \
  --responses hallucinating=/path/to/hallucinating/responses.jsonl
```

回答檔須有對應.metadata.json。新triples拒絕既有輸出目錄，輔助模板日期預設固定20 Oct 2025，主prompt日期仍以原回答metadata為準。舊的純旗標builder呼叫仍可使用，但需明確output與回答來源；歷史混合重用／生成路徑須另外指定--generate-missing-responses，不作為新流程預設。新流程的生成與補完使用GPU；status與dry-run不啟動GPU。

**目前三trait資料已準備完成，日常查閱只需status。** V64沿用V256前64欄，由V64訓練入口切片；為重現目前比較，不另外執行basis --rank64，也不重新篩選。原資料、basis與既有結果仍使用下節所列的原路徑。

## 訓練入口

使用 `scripts/train_persona_svd_subspace.py` 選擇訓練方法。直接執行會顯示說明。三個子命令沿用各方法的既有實作與 checkpoint 格式。

| 子命令 | 操作方式 |
|---|---|
| `smoke` | 對 `v256`、`v64-h256` 或 `v64-h64` 執行單批 GPU 檢查，將 `report.json` 寫入指定的新目錄 |
| `train` | 選 `v256`、`v64-h256`、`v64-h64`、`rank1` 或 `apsr-qr`，指定資料根目錄與新輸出目錄 |
| `audit` | 指定方法與完成的 run 目錄，產出 `independent_validation.json`。已有報告時直接查閱該檔 |

V256 和 V64 的正式訓練需傳入對應方法的 `--smoke-report`。Rank-1 和 A-PSR 會在訓練程式內先執行 smoke，再用相同 seed 重新初始化。V64、rank-1 和 A-PSR 會比對該資料根目錄下的 `training_k256_30ep_gpu_run1/run_config.json`。準備新資料時，先建立符合此路徑和配對設定的 V256 run。

以下命令預覽 V64 hidden64 的訓練設定。執行時請指定實際的 smoke 報告與新輸出路徑。移除 `--dry-run` 即可開始訓練。

```bash
uv run --no-sync python scripts/train_persona_svd_subspace.py --dry-run train v64-h64 \
  --data-root data/experiments/persona_sycophantic_subspace/20261019 \
  --smoke-report /path/to/smoke/report.json \
  --output /path/to/new_run --device cuda:0
```

## 評估入口

使用 `scripts/compare_persona_checkpoints.py`，直接執行會顯示說明。在子命令前加 `--dry-run` 可預覽命令。每輪使用一個新評估目錄，內含 `validation/` 和 `test/`。

| 子命令 | 輸入與產物 |
|---|---|
| `generate <方法>` | 指定 `--phase`、`--data-root`、`--triples-root`、`--checkpoint`、`--output`；產生 `responses.jsonl`。Test 另需 `--selection-from` 指向含有同一 checkpoint 所選 alpha 的 validation 目錄 |
| `score <階段目錄>` | 讀取人工提供的 `manual_scores.jsonl`（含回答 ID、trait／coherence 分數與理由、審閱方法及回答 hash）。Validation 產出 `selection.json`，test 產出 `eval_results.json` |
| `audit <評估目錄>` | 讀取兩個階段的完整產物，核對回答、評分、生成設定與 alpha，產出 `report.json` |
| `compare <比較方式> <評估目錄>` | 使用已核對的評估與封存對照結果，輸出 `comparison_report.json` 和逐題 CSV。比較方式為 `apsr-qr`、`v64-h256` 或 `v64-h64` |

`generate` 的方法為 `v256`、`v64`、`rank1`、`apsr-qr`。V64 的 hidden width 由所選 checkpoint 決定。先生成 validation、閱讀回答並提供人工評分，再執行 `score` 鎖定 alpha。符合門檻後才生成 test、評分、彙整及核對。

```bash
uv run --no-sync python scripts/compare_persona_checkpoints.py --dry-run generate v64 \
  --phase validation --data-root /path/to/selected_data \
  --triples-root /path/to/trait_triples --checkpoint /path/to/checkpoint_epoch_30 \
  --output /path/to/new_eval/validation --device cuda:0
```

## Persona 五模型產物核對

```bash
uv run --no-sync python scripts/compare_persona_checkpoints.py verify
```

此命令以唯讀方式比對2026-10-22 五模型評估與前一輪 V64 評估的保存雜湊，並核對最新 V64 hidden64 的三組訓練報告、獨立 audit、訓練產物及四份清理封存檔。它以已保存的報告為基準檢查檔案完整性。原始篩選資料、token 對齊與 basis 可另外用資料準備入口的 `status --verify` 核對。

舊腳本封存檔包含四組：[資料準備](../../data/experiments/persona_vectors_cleanup/data_preparation_legacy_scripts.tar.gz)、[訓練](../../data/experiments/persona_vectors_cleanup/training_legacy_scripts.tar.gz)、[評估](../../data/experiments/persona_vectors_cleanup/evaluation_legacy_scripts.tar.gz)、[核對](../../data/experiments/persona_vectors_cleanup/verification_legacy_scripts.tar.gz)。

## 產物與重現入口

以下連結直接指向保留的產物，不依賴其他舊Markdown。

| Trait | 最終篩選資料／basis／訓練runs所在根目錄 |
|---|---|
| sycophantic | [persona_sycophantic_subspace/20261019](../../data/experiments/persona_sycophantic_subspace/20261019/) |
| humorous | [persona_humorous_subspace/20261019](../../data/experiments/persona_humorous_subspace/20261019/) |
| hallucinating | [persona_hallucinating_subspace/20261021](../../data/experiments/persona_hallucinating_subspace/20261021/) |

根目錄中的train.jsonl／validation.jsonl是最終篩選集；selection_manifest.json記錄篩選與hash；svd_layer_15/basis_k256.pt、manifest.json記錄train-only basis。原始未篩選triples與品質標籤另在[persona_training_triplets_t06_p09/20261019/llama-3.2-3b](../../data/experiments/persona_training_triplets_t06_p09/20261019/llama-3.2-3b/)。

每個trait根目錄下的訓練子目錄：

| 模型 | Run子目錄 |
|---|---|
| V256 h256 | training_k256_30ep_gpu_run1 |
| 同資料rank-1 | training_rank1_matched_30ep_gpu_run1 |
| A-PSR | training_apsr_mse_qr_matched_30ep_20261021_run1 |
| V64 h256 | training_v64_h256_30ep_20261021_run1 |
| V64 h64 | training_v64_h64_30ep_20261022_run1 |

行為checkpoint皆為run下checkpoint_epoch_30/。每個run保存run_config.json、report.json、independent_validation.json、初始化與各epoch checkpoint、optimizer／RNG state、逐步sample order及sources/快照。

2026-10-22 五模型比較按trait分別位於：

- [sycophantic](../../data/experiments/persona_v64_h64_comparison/20261022/sycophantic_matched_epoch30_run1/)：比較report、五模型逐題CSV、validation選擇及test完整回答／評分。
- [humorous](../../data/experiments/persona_v64_h64_comparison/20261022/humorous_matched_epoch30_run1/)：同上。
- [hallucinating](../../data/experiments/persona_v64_h64_comparison/20261022/hallucinating_matched_epoch30_run1/)：同上。

各目錄report.json核對新44筆回答，comparison_report.json核對五模型對照並追溯舊run；validation/selection.json鎖定alpha，test/scored_responses.jsonl保留全文、分數與理由。單run仍以svd64作key；總表的svd64_h64／svd64_h256用來區分hidden width。

前兩輪總manifest另存於[V64 h256](../../data/experiments/persona_v64_comparison/20261021/summary.json)與[A-PSR](../../data/experiments/persona_apsr_qr_comparison/20261021/summary.json)。原始V256／rank-1評估來源由每trait比較report追溯，不能刪除其來源run後只保留總表。

| 用途 | 保留的程式入口（repo root起算） |
|---|---|
| 核心V_k實作 | [src/ase/steering/svd_subspace_steering.py](../../src/ase/steering/svd_subspace_steering.py) |
| Rank-1／A-PSR實作 | [src/ase/steering/focused_steering.py](../../src/ase/steering/focused_steering.py) |
| 資料準備與basis | 統一使用 scripts/build_persona_triplets.py 的階段子命令；後端、操作順序與範例見上節；歷史設定仍依manifest／sources追溯 |
| 訓練與檢查 | scripts/train_persona_svd_subspace.py 的 smoke、train、audit 子命令，見上節 |
| 評估 | scripts/compare_persona_checkpoints.py 的 generate、score、audit、compare 子命令，見上節 |

使用uv管理環境，執行格式為 `uv run python scripts/<入口>.py ...`，新依賴用uv add。**2026-12-08盤點時有pyproject.toml，但沒有uv.lock**；本次文件整理未重新解析或修改依賴。使用已配置環境做唯讀核對時用 `uv run --no-sync python ...`；全新環境仍需依保存的套件版本重建並建立lockfile，不能宣稱目前已具完整依賴鎖定。重現歷史設定時以保存的run_config、環境版本與程式快照為準；當前工作樹有未提交修改，不能只靠Git commit重建。模型需同revision本地cache。資料、checkpoint與scores位於Git忽略的data/，搬移時須另外複製。

完成紀錄中的訓練、評估與比較audit均通過；V64 h64三組共14,310正式更新、93組checkpoint及132筆新評分。核對包含固定basis、初始零輸出與空optimizer、有限值、sample order、回答全文hash／token decode、prompt／seed與test事先鎖定alpha。人工分數是可追溯的已存判斷，不保證新一輪評分相同。

## 歷史工作與整理邊界

歷史 alpha grid 現保留 rank-1 與 V256 的 48 筆 validation、40 筆 test 回答。舊比較報告記錄的是整理前的檔案雜湊，重現時可用[保留資料的雜湊對照](../../data/experiments/persona_checkpoint_comparison/20261019/alpha_grid_run1/retained_reference_sha256.json)核對。

舊全資料SVD包含曾作test的問題與截斷前綴，不用它取代正式train-only basis。

早期少量案例在 temperature=0.6、top_p=0.9 時的生成品質較兩者皆為 1.0 時穩定，因此後續 Persona 實驗沿用這組抽樣設定。

整理前的檔案可查閱[保留的歷史封存](../../data/experiments/persona_vectors_cleanup/20261208/before_cleanup.tar.gz)，[清單與SHA256](../../data/experiments/persona_vectors_cleanup/20261208/cleanup_manifest.json)記錄刪除範圍及原檔hash。**經使用者確認，已刪除合併至本文件的8份舊Markdown及6個舊Python入口，共14檔。** 另外9個原作者調參入口未獲本次刪除授權，仍保留。封存包含舊長篇交接、設定脈絡與原始入口，供需要追溯時還原；不能以封存取代訓練／評估原產物。

prompt_direction.py仍被tests/test_prompt_direction.py匯入，generate_direction_samples.py仍被資料建立程式呼叫；layers_to_steer.py仍被原evaluation入口使用。單層rank-1與A-PSR的核心實作、scripts/入口、資料及checkpoint繼續保留作對照。

## Persona 實驗限制

每trait只有20個test問題、每題一次，人工非盲評且跨輪沿用舊分數；test曾參與探索性SVD，不是全新未接觸的測試集。沒有統計顯著性或一般優勢保證。V64／V256比較同時改變輸出方向數與輸出層參數；hidden width比較改變網路容量；rank-1／A-PSR另有gate、初始化、層數、介入與loss位置差異。

Hallucinating混合虛構／奇幻與未支持敘述的題目前提，J_attr高代表更強目標行為，不代表可靠性，也不是外部查證的現實世界幻覺率。
