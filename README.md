<p align="center">
  <img src="assets/header.svg" width="100%" alt="Synthetic Fruit · Subject 11 Synthetic Data"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Subject%2011-Synthetic%20Data-f6f1e7?style=flat-square&labelColor=2b2620"/>
  <img src="https://img.shields.io/badge/status-Day%2001%20of%2005-c8102e?style=flat-square&labelColor=2b2620"/>
  <img src="https://img.shields.io/badge/dataset-Fruits--360-e0a100?style=flat-square&labelColor=2b2620"/>
</p>

<br/>

> *Data is scarce. So we make more — and then we prove it was worth making.*

데이터가 부족할 때 증강과 생성 모델로 학습 데이터를 늘리고, **늘린 데이터가 정말 쓸 만한지**까지 검증하는 합성 데이터 실습이에요. 사과 한 종류(Fruits-360 `Apple Red 1`)로 시작해서, 모든 합성 이미지가 어디서 왔는지 추적되도록 만드는 데 집중했어요.

진행 중인 교과라 일차가 끝날 때마다 이 문서를 이어서 채워요.

<br/>

<table>
  <tr>
    <td align="center"><h3>656</h3><sub>원본 이미지</sub></td>
    <td align="center"><h3>838</h3><sub>증강 이미지</sub></td>
    <td align="center"><h3>32</h3><sub>VAE latent</sub></td>
    <td align="center"><h3>0</h3><sub>데이터 누수</sub></td>
  </tr>
</table>

---

## i. Tools

<table>
  <tr>
    <td width="160"><b>Generative</b></td>
    <td><img src="https://skillicons.dev/icons?i=pytorch,py&theme=light" height="40"/></td>
    <td>Convolutional VAE 학습 · 재구성 · 랜덤 샘플 생성 (torch, torchvision)</td>
  </tr>
  <tr>
    <td><b>Image</b></td>
    <td><img src="https://skillicons.dev/icons?i=opencv&theme=light" height="40"/> &nbsp;
      <img src="https://img.shields.io/badge/Pillow-2b2620?style=flat-square" height="26"/></td>
    <td>밝기 · 회전 · 블러 · 노이즈 증강, QA 그리드</td>
  </tr>
  <tr>
    <td><b>Traceability</b></td>
    <td><img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" height="26"/>
      <img src="https://img.shields.io/badge/SHA--256-c8102e?style=flat-square" height="26"/></td>
    <td>split manifest · 증강 metadata · loss 기록, 해시로 출처와 중복 검사</td>
  </tr>
</table>

---

## ii. Architecture

<p align="center"><img src="assets/architecture.svg" width="100%" alt="data lineage"/></p>

증강 이미지는 원본과 **같은 split 안에서만** 만들어지고, 각 이미지마다 원본 SHA-256 · 방법 · 파라미터 · seed · 검수 상태(`approved`)가 `synthetic_metadata.csv`에 남아요. 그래서 마지막 누수 점검에서 "이 합성 이미지가 test 원본에서 나온 건 아닌지"를 해시로 다시 확인할 수 있어요.

<details>
<summary><b>Mermaid 버전</b></summary>

```mermaid
flowchart LR
    A[source_train / source_test] --> B[split_manifest.csv<br/>그룹 단위 분할]
    B --> C[augment<br/>train만]
    B --> D[VAE 학습]
    C --> E[synthetic_metadata.csv]
    D --> F[생성 · 재구성 샘플]
    E & F --> G[QA 그리드]
    G --> H[leakage_check.txt]
```
</details>

---

## iii. Pipeline

<p align="center"><img src="assets/pipeline.svg" width="100%" alt="pipeline"/></p>

| Step | Script | 하는 일 |
|:-:|---|---|
| 00 | `00_check_env.py` | Python · OpenCV · PyTorch · CUDA 버전 확인 |
| 01 | `01_check_dataset.py` | 이미지 수, 읽히지 않는 파일 점검 |
| 02 | `02_prepare_split.py` | 같은 원본에서 나온 이미지가 섞이지 않게 **source_group 단위** train / val / test |
| 03 | `03_augment_preview.py` | 증강 방법별 미리보기 |
| 04 | `04_augment_train.py` | train만 증강 · 원본 해시 · 파라미터 · seed 기록 |
| 05 | `05_train_vae.py` | VAE 학습 (`--epochs`, `--latent`) · loss · 재구성 · 생성 샘플 저장 |
| 06 | `06_qa_images.py` | 사람 검수용 샘플 그리드 · 자동 QA |
| 07 | `07_check_leakage.py` | split 간 · 증강-원본 간 중복 검사 |

---

## iv. Gallery

### Augmentation

<p align="center"><img src="docs/day01_augmentation_grid.jpg" width="90%"/></p>

### VAE — reconstruction

<p align="center">
  <img src="docs/day01_vae_reconstruction.png" width="72%"/><br/>
  <sub><i>위: 원본 validation · 아래: VAE 재구성 (latent 32, 20 epoch)</i></sub>
</p>

### VAE — how samples grow

<p align="center">
  <img src="docs/day01_vae_epochs.png" width="96%"/><br/>
  <sub><i>같은 latent 32 모델이 epoch 1 → 20으로 갈수록 랜덤 샘플이 사과 형태를 갖춰가는 과정</i></sub>
</p>

### Training curve

<p align="center"><img src="docs/day01_vae_loss.png" width="80%"/></p>

| Epoch | Train Loss | Val Loss | Val Recon | Val KL |
|:-:|:-:|:-:|:-:|:-:|
| 20 | 0.00527 | 0.00534 | 0.00383 | 1.507 |

### Split · Leakage

<table>
  <tr>
    <td>

| Split | 이미지 |
|---|:-:|
| train | 419 |
| val | 73 |
| test | 164 |

</td>
    <td>

| 검사 | 결과 |
|---|:-:|
| train-val 중복 | 0 |
| train-test 중복 | 0 |
| val-test 중복 | 0 |
| 증강 출처 오류 | 0 |

</td>
  </tr>
</table>

---

## v. Roadmap

| Day | 주제 | 상태 |
|:-:|---|:-:|
| 01 | 이미지 증강 · VAE · QA · 누수 점검 (Apple Red 1) | **done** |
| 02 | GAN · WGAN-GP · Diffusion 비교 | next |
| 03 | Detection용 Cut-Paste 합성 · YOLO BBox | next |
| 04 | BlenderProc 3D 렌더링 · YCB-V Segmentation | next |
| 05 | KTH Keypoint Sequence 증강 · 성능 검증 | next |

---

## vi. Notes

- **증강은 split 안에서만.** 이미지 단위로 나누면 같은 사과의 변형본이 train과 test에 동시에 들어가요. 그래서 원본 그룹 단위로 나누고, 해시로 다시 검증했어요.
- **VAE는 형태와 색은 잡지만 질감은 뭉개요.** 64×64 · latent 32 설정의 한계예요. Day 02에서 GAN 계열과 비교할 지점이에요.
- **합성 데이터는 만드는 것보다 기록이 어려워요.** `approved` 컬럼(기본 `pending`)으로 사람 검수 상태를 이미지마다 남기게 설계했어요.
- Mini Challenge(`Banana 1`)는 아직 진행 전이에요.

---

## vii. Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python day01_image_aug_vae/scripts/00_check_env.py
python day01_image_aug_vae/scripts/05_train_vae.py --epochs 20 --latent 32
```

```text
subject11_synthetic_data/
├── day01_image_aug_vae/
│   ├── scripts/   00~07
│   └── src/       day01_common.py
├── assets/        header · architecture · pipeline
├── docs/          gallery images
└── requirements.txt
```

<sub>`data/` · `models/` · `results/` · `reports/`는 용량 문제로 제외 · Images: [Fruits-360](https://github.com/fruits-360/fruits-360-100x100) (CC BY-SA 4.0)</sub>
