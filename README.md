# 배우 동작 분류를 활용한 Houdini 에너지 FX 가이드 생성

수업에서 제공한 ActionMLP를 기준으로 관절 좌표와 이동 범위를 비교한 기말 프로젝트다. 한 팔 휘두르기에는 손목 궤적 한 줄, 양팔 펼치기에는 두 줄, 발 구르기에는 착지 지점의 원형 파동을 생성한다.

## 실행 방법

Windows에서 Python 3.11로 확인했다. ZIP을 풀고 README.md가 있는 폴더에서 다음 명령을 순서대로 실행한다. 원본 영상과 Houdini 없이도 학습과 비교 영상 생성까지 실행할 수 있다.

```bash
python -m pip install -r requirements.txt
python run.py --replay
python compare_cnn.py
python demo.py
```

1. 수업 p1_2 단계의 입력은 data/keypoints에 저장한 MediaPipe 좌표다. scripts/pose.py에서 발 높이를 보정한다.
2. p2 단계에서는 data/labels.csv의 학습·검증·테스트 구분을 따른다. 원본별 구간은 data/segments.csv에 기록했다.
3. p3 단계에서는 run.py가 다섯 입력으로 MLP를 학습하고 검증 정확도와 손실로 모델을 선택한다. compare_cnn.py는 같은 분할에서 1D CNN과 기본 MLP를 별도로 비교한다. 재학습 시 checkpoints의 모델 파일을 갱신한다.
4. p4 단계에서는 run.py가 테스트 결과와 FX 가이드를 저장한다. demo.py 실행 후 output/ActionFX.mp4에서 관절 골격, 합성 결과, 예측과 정답을 비교할 수 있다. FFmpeg가 있으면 H.264, 없으면 OpenCV의 MP4V로 저장한다.

직접 촬영한 원본과 데모 영상은 저장소에서 제외했다. 골격 영상은 저장된 좌표로 로컬에서 생성한다. 실제 촬영 화면을 사용한 데모는 별도 제출용이다.

## 데이터와 결과

직접 촬영한 원본 7개에서 1.5초씩 85개 클립을 추출했다. 학습 47개, 검증 10개, 테스트 28개이며 같은 원본의 클립은 하나의 분할에만 포함했다. 추가 NPZ 두 개는 착지 시점을 확인하기 위해 뒤 16프레임을 포함한 FX 전용 좌표다.

| 모델 | 검증 정답 수 |
| --- | ---: |
| 전체 관절 MLP | 9/10 |
| 주요 관절 MLP | 7/10 |
| 주요 관절과 속도 MLP | 6/10 |
| 관절별 3D 이동 범위 MLP | 10/10 |
| 3D 및 화면 이동 범위 MLP | 10/10 |
| 전체 관절 1D CNN | 7/10 |

기본 모델은 테스트에서 17/28을 맞혔다. 발 구르기 9개 중 6개를 한 팔 휘두르기로 예측한 결과를 보고 손목과 발목 등 관절별 이동 범위를 입력으로 사용했다. 검증 손실이 가장 낮은 3D 이동 범위 모델은 같은 테스트에서 28/28을 맞혔다. 이 결과는 기존 오류를 참고한 재평가다. 움직임의 순서가 사라져 양팔을 모으는 동작과 펼치는 동작을 구분하는 데 한계가 있다.

- results/validation.csv 및 results/cnn_comparison/validation.csv에서 검증 결과를 확인한다.
- results/baseline_test 및 results/test에 예측 CSV, 오분류 목록, 혼동 행렬이 저장된다.
- checkpoints/best_mlp.pth에 모델 가중치, 입력 방식과 클래스 순서가 저장된다.

## Houdini 연동 (선택)

학습 후 Houdini 22.0.508에서 build_fx.bat을 실행하거나 Houdini Command Line Tools에서 `hython scripts/build_scene.py`를 실행한다. output/houdini에 생성된 장면을 열고 Motion_FX 안의 Read_Guide에서 results/guides의 CSV를 선택한다. 1프레임부터 재생하면 Energy 노드가 손목 궤적 또는 발 접촉 파동을 생성한다.
