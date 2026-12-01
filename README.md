# Subject 11 · 합성 데이터 생성과 검증

AI Vision 과정 교과 11 실습 코드.
데이터셋 점검·split → 이미지 증강 → VAE 학습으로 합성 이미지 생성 → 품질 QA·데이터 누수 점검까지 구현.
데이터·학습된 가중치는 용량 문제로 제외. 진도에 맞춰 일차별로 추가 중.

## 구성
| Day | 내용 | 코드 |
|---|---|---|
| 01 | 이미지 증강, VAE 학습, 합성 이미지 QA, 누수 점검 | `day01_image_aug_vae/scripts/00`~`07`, `src/day01_common.py` |

## Stack
Python · PyTorch · OpenCV · NumPy

## 실행
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python day01_image_aug_vae/scripts/00_check_env.py
```
