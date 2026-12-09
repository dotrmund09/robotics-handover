---
date: 2026-12-10
tags:
  - handover
  - study/isaac-lab
  - vision
---

# 4뷰 Point Cloud Fusion 새 PC 설치 및 다운로드

상위: [1주차 안내사항](../00%20%EC%95%88%EB%82%B4%EC%82%AC%ED%95%AD.md) · 코드 설명: [4뷰 Point Cloud Fusion 실행 가이드](4%EB%B7%B0%20Point%20Cloud%20Fusion%20%EC%8B%A4%ED%96%89%20%EA%B0%80%EC%9D%B4%EB%93%9C.md)

Ubuntu 22.04 x86_64의 Bash 터미널을 기준으로 작성했다. **먼저 배포 ZIP의 샘플 4뷰를 융합해 설치를 확인하고, 새 촬영이 필요할 때 Isaac Sim/Lab을 추가한다.** 새 PC 전체 설치와 GPU 촬영은 아직 실행 검증하지 않았으며, 샘플 융합은 기존 PC에서 검증했다.

## 1. 코드와 샘플 다운로드

공개 저장소: [dotrmund09/robotics-handover](https://github.com/dotrmund09/robotics-handover)

### Git으로 받기

```bash
sudo apt update
sudo apt install -y git libgl1 libglib2.0-0
mkdir -p "$HOME/Projects"
git clone https://github.com/dotrmund09/robotics-handover.git "$HOME/Projects/robotics-handover"
vision4view_code_dir="$HOME/Projects/robotics-handover/인수인계/Isaac Sim study/1주차 COMPUTER VISION/코드/4view_pointcloud_fusion"
cd "$vision4view_code_dir"
```

최신 안내와 코드를 받으려면 저장소 폴더에서 `git pull`을 실행한다. 새 터미널에서는 Conda 환경 활성화와 함께 `vision4view_code_dir`를 다시 지정한다.

### ZIP으로 받기

배포 파일: [4view_pointcloud_fusion.zip](4view_pointcloud_fusion.zip)

[공개 저장소](https://github.com/dotrmund09/robotics-handover)에서 위 파일을 열어 **Download raw file**로 저장하거나, Vault의 ZIP을 새 PC `Downloads/`로 복사한다. 이 ZIP에는 확인한 로컬 코드가 포함되어 있다.

포함 내용:

- `static_multicamera_capture.py`, `multiview_fusion.py`: 확인한 원문 코드
- `requirements-fusion.txt`: 융합용 패키지와 검증 버전
- `sample_data/view_000`–`view_003`: 각 뷰의 `rgb.png`, `depth_m.npy`, `metadata.yaml`
- `source_manifest.json`, `sample_manifest.json`, `SHA256SUMS`: 출처·검증 조건·파일 해시
- `INSTALL.md`: 이 설치 안내의 공통 설치 절차까지 포함한 배포본

압축을 풀고 코드 폴더로 이동한다. 이미 같은 이름의 작업 폴더가 있다면 다른 빈 폴더에 푼다.

```bash
sudo apt update
sudo apt install -y unzip libgl1 libglib2.0-0
mkdir -p "$HOME/Projects"
unzip "$HOME/Downloads/4view_pointcloud_fusion.zip" -d "$HOME/Projects"
cd "$HOME/Projects/4view_pointcloud_fusion"
sha256sum -c SHA256SUMS
vision4view_code_dir="$HOME/Projects/4view_pointcloud_fusion"
```

모든 항목이 `OK`인지 확인한다. 이후 명령은 이 코드 폴더에서 실행한다.

## 2. 저장된 4뷰 융합용 환경 설치

[Miniconda 공식 설치 안내](https://www.anaconda.com/docs/getting-started/miniconda/install)를 따라 설치하고 터미널을 다시 연다. `conda --version`이 출력되는지 확인한다.

```bash
conda create -n vision4view python=3.11 -y
conda activate vision4view
cd "$vision4view_code_dir"
python -m pip install --upgrade pip
python -m pip install -r requirements-fusion.txt
python -c "import cv2, numpy, open3d, yaml, scipy; print('fusion imports OK')"
```

샘플 융합 계산은 CPU에서 실행하며, Isaac Sim·CUDA 설치 없이 수행할 수 있다. `--visualize`를 사용할 때는 Open3D 창을 표시할 수 있는 그래픽 환경이 필요하다.

## 3. 샘플 실행과 성공 기준

```bash
python multiview_fusion.py \
  --input-dir sample_data \
  --output-dir results/sample/fusion \
  --view-output-dir results/sample/views
```

다음 세 파일이 생성되면 출력 경로가 정상이다.

```text
results/sample/fusion/merged_scene.ply
results/sample/fusion/merged_object.ply
results/sample/fusion/fusion_summary.yaml
```

`fusion_summary.yaml`의 `views`에 `view_000`–`view_003` 네 항목이 있어야 한다. 동일 입력·기본값으로 기존 PC에서 확인한 결과는 장면 167,664점, 물체 12,140점이다. 다른 플랫폼의 수치 라이브러리·병렬 처리에 따라 세부 수치는 달라질 수 있으므로, 네 입력의 처리와 비어 있지 않은 출력도 함께 확인한다.

점군 확인은 위 명령에 `--visualize`를 추가해 다시 실행한다. 융합·저장만 할 때는 이 옵션을 생략한다.

## 4. 새 촬영을 위한 Isaac Sim 및 Isaac Lab 설치

기존 실습의 재현 기준으로 **Isaac Sim 5.1.0 + Isaac Lab v2.3.2 + Python 3.11**을 사용한다. 공식 5.1.0 문서는 현재 이 릴리스를 지원 종료로 표시하므로, 아래는 기존 코드용 버전 고정 안내다. [Isaac Sim Python 설치](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html), [Isaac Lab v2.3.2 pip 설치](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/pip_installation.html)

촬영 PC는 RT Core가 있는 NVIDIA GPU와 해당 버전의 드라이버 요구사항을 충족해야 한다. Isaac Lab 기본 기준은 RAM 32GB 이상, VRAM 16GB 이상이다. [Isaac Lab 요구사항](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html), [Isaac Sim GPU 요구사항](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

GRASP PLANNING과 공통인 준비·설치 절차는 아래 기존 노트의 1·2절을 사용한다. 해당 환경이 이미 있으면 재설치하지 않고 다음 명령으로 진행한다. 아래 공통 절차는 `isaaclab`이라는 Conda 환경을 만든다.

## 1. PC 준비

- RAM 32 GB 이상 / GPU VRAM 16 GB 이상: Isaac Lab 2.3.2 공식 기본 요구사항
- NVIDIA 드라이버 설치 후 재부팅
- 확인: `nvidia-smi`에서 GPU와 드라이버 표시
- [Miniconda 설치](https://www.anaconda.com/docs/getting-started/miniconda/install#linux-2) 후 터미널 재시작
- 확인: `conda --version`

```bash
sudo apt update
sudo apt install -y git cmake build-essential unzip
```

## 2. Isaac Sim / Isaac Lab 설치

```bash
conda create -n isaaclab python=3.11 -y
conda activate isaaclab
python -m pip install --upgrade pip
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

cd "$HOME"
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
./isaaclab.sh --install
export ISAACLAB_PATH="$HOME/IsaacLab"
```

- 최초 실행 시 Isaac Sim 라이선스 안내 확인
- 설치 확인:

```bash
"$ISAACLAB_PATH/isaaclab.sh" -p "$ISAACLAB_PATH/scripts/tutorials/00_sim/create_empty.py" --headless
```

설치 후 4뷰 코드의 패키지를 같은 환경에 설치한다.

```bash
conda activate isaaclab
export ISAACLAB_PATH="$HOME/IsaacLab"
cd "$vision4view_code_dir"
python -m pip install -r requirements-fusion.txt
python -c "import cv2, numpy, open3d, yaml, scipy; from isaaclab.app import AppLauncher; print('capture imports OK')"
```

## 5. 촬영용 물체 모델 받기

촬영 코드는 Isaac asset root 아래 `Isaac/Props/YCB/Axis_Aligned_Physics/003_cracker_box.usd`를 사용한다. 첫 촬영은 인터넷 연결 상태에서 실행해 Isaac Sim이 USD와 참조하는 mesh·texture를 읽게 한다. 테이블·바닥·조명은 코드에서 생성한다. 샘플 데이터 융합에는 이 USD가 필요하지 않다.

공식 asset은 클라우드에서 제공되며 처음 로딩 시 다운로드 시간이 걸릴 수 있다. [Isaac Lab Asset Caching](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/asset_caching.html)

인터넷이 제한된 PC에서는 [Isaac Sim 5.1.0 다운로드 페이지의 Assets](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html)와 [Local Assets Packs 절차](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_faq.html#local-assets-packs)를 따라 자산 팩을 먼저 받는다. 이 코드는 `ISAAC_NUCLEUS_DIR`를 통해 asset root를 결정하므로 해당 설치 버전의 root 설정도 확인한다. USD 단일 파일만 옮기면 참조 mesh·texture가 빠질 수 있다. 오프라인 촬영 경로는 이번에 검증하지 않았다.

## 6. 새 4뷰 촬영 후 융합

```bash
conda activate isaaclab
export ISAACLAB_PATH="$HOME/IsaacLab"
cd "$vision4view_code_dir"

"$ISAACLAB_PATH/isaaclab.sh" -p static_multicamera_capture.py \
  --enable_cameras --headless \
  --output-dir captures/new_four_views

python multiview_fusion.py \
  --input-dir captures/new_four_views \
  --output-dir results/new_four_views/fusion \
  --view-output-dir results/new_four_views/views
```

첫 명령의 `[SAVE] view_000`–`view_003`과 `[DONE]`을 확인한 뒤 두 번째 명령을 실행한다. 촬영 GUI를 보려면 `--headless`를 생략한다. 촬영 결과 경로는 기존 데이터와 섞이지 않도록 비어 있는 폴더를 사용한다.

## 7. 문제 확인

| 증상 | 확인할 내용 |
|---|---|
| `conda: command not found` | Miniconda 설치·터미널 재시작·셸 초기화 확인 |
| `No module named open3d` 또는 `cv2` | 현재 Conda 환경에서 `python -m pip install -r requirements-fusion.txt` 실행 |
| `libGL.so.1` 또는 GLib 관련 로드 오류 | 1절의 `libgl1`, `libglib2.0-0` 설치 확인 |
| `No module named isaaclab` | 촬영용 `isaaclab` 환경 활성화와 Isaac Lab 설치 완료 여부 확인 |
| Isaac Sim wheel을 찾지 못함 | Python 3.11·Linux x86_64·GLIBC 2.35 이상 여부 확인. [공식 설치 조건](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) |
| USD 로드 실패 | 인터넷·asset root·YCB USD와 참조 파일 접근 확인 |
| 점군이 비어 있음 | RGB·depth·metadata 조합, 유효 depth 범위, crop 범위 확인 |
| Open3D 창이 열리지 않음 | `--visualize` 없이 융합·저장을 먼저 확인 |

코드의 수식·기본 설정·검증 상세는 [4뷰 Point Cloud Fusion 실행 가이드](4%EB%B7%B0%20Point%20Cloud%20Fusion%20%EC%8B%A4%ED%96%89%20%EA%B0%80%EC%9D%B4%EB%93%9C.md)에서 관리한다.
