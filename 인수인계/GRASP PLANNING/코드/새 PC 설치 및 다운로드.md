# 새 PC 설치 및 다운로드

- 대상: Ubuntu 22.04 x86_64 + NVIDIA GPU
- 순서: 드라이버 → Conda → Isaac Sim/Lab → 실습 코드 → 모델·데이터 → 실행 확인
- 명령은 Ubuntu 터미널(Bash)에서 블록별로 실행
- 이 PC에서는 설치·다운로드 실행 미검증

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

## 3. 실습 코드·모델·데이터 다운로드

```bash
cd "$HOME"
git clone --recursive https://github.com/gist-ailab/AILAB-summer-school-2026.git
cd AILAB-summer-school-2026
conda activate isaaclab
bash setup.sh
```

- `setup.sh`: 의존성 설치 + Google Drive 다운로드 + 압축 해제
- 포함: 에셋, SAM3, Contact-GraspNet, 다른 교시 자료, Day3 데이터 약 3.6 GB
- GRASP PLANNING 외 자료도 함께 다운로드하는 전체 설치 방식
- 인수인계 기준 코드: [보관된 README](https://github.com/gist-ailab/AILAB-summer-school-2026/blob/bc1c23860ec8db0482c285e614233705d4f04be1/README.md)
- 위 `git clone`: 원격 저장소의 현재 코드 다운로드, Vault 보관본과 차이 가능
- 정확한 재현: 전달자가 검증한 저장소 전체와 Git 커밋을 함께 전달
- 다운로드 실패: [원본 데이터 폴더](https://drive.google.com/drive/folders/1R9UEEVVQ4NwvMMGxt6rcmUoqW5ILYktq)의 접근 권한·용량 제한 확인

## 4. 필수 파일 확인

```bash
test -d data/assets && echo "assets OK"
test -s data/checkpoint/sam3/sam3.1_multiplex.pt && echo "SAM3 OK"
test -s data/checkpoint/contact_grasp_ckpt/ckpt-iter-60000_gc6d.pth && echo "Contact-GraspNet OK"
git rev-parse HEAD
```

- OK 세 항목 확인
- 커밋 출력값: 설치한 코드 버전으로 기록
- 파일 존재 확인과 실제 모델 로드 성공은 별도

## 5. 실습 시작

```bash
conda activate isaaclab
export ISAACLAB_PATH="$HOME/IsaacLab"
cd "$HOME/AILAB-summer-school-2026"
"$ISAACLAB_PATH/isaaclab.sh" -p day2/day2_4.1.observation_answer.py --enable_cameras
```

- 다음 단계: [GRASP PLANNING 코드 및 실행 가이드](GRASP%20PLANNING%20%EC%BD%94%EB%93%9C%20%EB%B0%8F%20%EC%8B%A4%ED%96%89%20%EA%B0%80%EC%9D%B4%EB%93%9C.md#3-%EC%8B%A4%ED%96%89)
- 새 터미널마다: Conda 활성화·`ISAACLAB_PATH` 지정·저장소 루트 이동

## 설치 기준

- [Isaac Lab 2.3.2 설치 요구사항](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html)
- [Isaac Lab 2.3.2 Quickstart](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/quickstart.html)
- Vault 보관본 `README.md`·`setup.sh` 대조
