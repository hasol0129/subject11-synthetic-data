<div align="center">

# Subject 11 · 합성 데이터 생성과 검증

데이터가 부족할 때 증강과 생성 모델로 학습 데이터를 늘리고, 늘린 데이터가 쓸 만한지 검증하는 과정 실습

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)

</div>

> 진행 중인 교과라 일차가 끝날 때마다 내용을 추가합니다. (현재 Day 01 완료)

---

## 1. 개요

| 항목 | 내용 |
|---|---|
| 과정 | AI Vision 과정 교과 11 · 5일 |
| 목표 | 증강 · VAE · GAN · 합성 렌더링으로 데이터를 늘리고, 품질 QA와 데이터 누수 점검까지 하는 합성 데이터 파이프라인 익히기 |
| 데이터 | Fruits-360 `Apple Red 1` (656장, Training/Test 구분 유지) |
| 핵심 결과 | 증강 838장 생성 + 출처 해시 기록, VAE(latent 32) 20 epoch 학습, split 간 누수 0건 |

---

## 2. 아키텍처 · 파이프라인

### 시스템 구성

```mermaid
flowchart LR
    subgraph Data["data/"]
        A[source_train<br/>source_test]
        B[split]
        C[augmented]
    end
    subgraph Code["scripts/ + src/day01_common.py"]
        D[01-02 점검 · 분할]
        E[03-04 증강]
        F[05 VAE 학습]
        G[06-07 QA · 누수 점검]
    end
    subgraph Out["결과"]
        H[models/*.pt]
        I[results/ 이미지 그리드]
        J[reports/ manifest · metadata · loss]
    end
    A --> D --> B
    B --> E --> C
    B --> F --> H
    F --> I
    C --> G --> J
    E --> J
```

### 데이터 흐름

```mermaid
flowchart LR
    A[원본 이미지] --> B[중복·손상 점검]
    B --> C[source 그룹 단위<br/>train / val / test 분할]
    C --> D[train만 증강<br/>밝기 · 회전 · 블러 · 노이즈]
    C --> E[VAE 학습<br/>64x64 · latent 32]
    D --> F[출처 해시 · 파라미터 기록]
    E --> G[재구성 · 랜덤 생성 샘플]
    F --> H[사람 검수용 QA 그리드]
    G --> H
    H --> I[누수 점검<br/>split 간 중복 0 확인]
```

---

## 3. 기술 스택

| 분류 | 기술 | 사용한 곳 |
|---|---|---|
| 데이터 처리 | pandas, NumPy | split manifest, 증강 metadata, loss 기록 |
| 이미지 처리 | OpenCV, Pillow | 밝기·회전·블러·노이즈 증강, QA 그리드 |
| 생성 모델 | PyTorch, torchvision | Convolutional VAE 학습 · 샘플 생성 |
| 검증 | hashlib (SHA-256) | 증강 이미지 출처 추적, split 간 중복 검사 |

---

## 4. 일차별 구현

| Day | 주제 | 핵심 구현 | 코드 |
|---|---|---|---|
| 01 | 이미지 증강 · VAE | 데이터 점검 → 그룹 단위 split → train 증강 → VAE 학습 → QA → 누수 점검 | `day01_image_aug_vae/scripts/00`~`07` |
| 02 | GAN · WGAN-GP · Diffusion | 예정 | |
| 03 | Detection용 Cut-Paste 합성 · YOLO BBox | 예정 | |
| 04 | BlenderProc 3D 렌더링 · YCB-V Segmentation | 예정 | |
| 05 | KTH Keypoint Sequence 증강 · 성능 검증 | 예정 | |

**Day 01 스크립트**

| 파일 | 하는 일 |
|---|---|
| `00_check_env.py` | Python · OpenCV · PyTorch · CUDA 환경 확인 |
| `01_check_dataset.py` | 이미지 수, 크기, 손상 파일 점검 |
| `02_prepare_split.py` | 같은 원본에서 나온 이미지가 섞이지 않게 그룹 단위 train/val/test 분할 |
| `03_augment_preview.py` | 증강 방법별 미리보기 |
| `04_augment_train.py` | train만 증강, 원본 SHA-256 · 파라미터 · seed를 metadata로 기록 |
| `05_train_vae.py` | VAE 학습 (`--epochs`, `--latent`), loss 기록, 재구성 · 생성 이미지 저장 |
| `06_qa_images.py` | 사람 검수용 샘플 그리드 생성 |
| `07_check_leakage.py` | split 간 · 증강-원본 간 중복 검사 |

---

## 5. 주요 결과

### 증강

<p align="center">
  <img src="docs/day01_augmentation_grid.jpg" width="85%" />
</p>

- train 이미지에서 838장 증강, 이미지마다 원본 해시 · 방법 · 파라미터 · seed · 검수 상태(`approved`) 기록

### VAE 재구성 (latent 32, 20 epoch)

<p align="center">
  <img src="docs/day01_vae_reconstruction.png" width="70%" />
  <br/><sub>위: 원본 validation 이미지 / 아래: VAE 재구성</sub>
</p>

| Epoch | Train Loss | Val Loss | Val Recon | Val KL |
|---:|---:|---:|---:|---:|
| 20 | 0.00527 | 0.00534 | 0.00383 | 1.507 |

### 데이터 분할 · 누수 점검

| Split | 이미지 수 |
|---|---:|
| train | 419 |
| val | 73 |
| test | 164 |

| 검사 항목 | 결과 |
|---|---:|
| train-val 중복 | 0 |
| train-test 중복 | 0 |
| val-test 중복 | 0 |
| 증강 출처 오류 | 0 |

---

## 6. 배운 점 · 한계

- 증강 이미지는 원본과 같은 split에만 있어야 함. 그래서 이미지 단위가 아니라 원본 그룹 단위로 나눴고, 해시로 다시 검증함
- VAE 재구성은 형태와 색은 잘 따라가지만 질감이 뭉개짐. 64x64, latent 32 설정의 한계라 Day 02 GAN 계열과 비교할 지점
- 합성 데이터는 만드는 것보다 출처 기록과 검수 상태 관리가 더 중요함. metadata의 `approved` 컬럼으로 사람 검수를 남기게 설계
- Mini Challenge(`Banana 1`)는 아직 진행하지 않음

---

## 7. 폴더 구조

```text
subject11_synthetic_data/
├── day01_image_aug_vae/
│   ├── scripts/     # 00~07 단계별 실습
│   └── src/         # day01_common.py (경로 · 이미지 목록 공통 함수)
├── docs/            # README 이미지
└── requirements.txt
```

## 8. 실행 방법

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python day01_image_aug_vae/scripts/00_check_env.py
python day01_image_aug_vae/scripts/05_train_vae.py --epochs 20 --latent 32
```

## 9. 데이터 · 출처

- `data/`, `models/`, `results/`, `reports/`는 용량 문제로 레포에서 제외
- 이미지: [Fruits-360](https://github.com/fruits-360/fruits-360-100x100) (CC BY-SA 4.0)
