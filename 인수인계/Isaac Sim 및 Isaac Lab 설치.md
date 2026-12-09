# Isaac Sim 및 Isaac Lab 설치

- 적용: Ubuntu 22.04 x86_64 + NVIDIA GPU
- 기준: Python 3.11 / Isaac Sim 5.1.0 / Isaac Lab 2.3.2
- 용도: 인수인계 프로젝트 공통 환경을 PC마다 한 번 설치
- 검증: 새 PC 전체 설치 미검증

## PC 준비

- 장비: RAM 32GB 이상 / GPU VRAM 16GB 이상
- GPU: RT Core가 있는 NVIDIA GPU
- 드라이버: 설치 후 재부팅 → `nvidia-smi` 확인
- Conda: [Miniconda 설치](https://www.anaconda.com/docs/getting-started/miniconda/install) → 터미널 재시작 → `conda --version` 확인
- 명령: Ubuntu Bash에서 블록별 실행

```bash
sudo apt update
sudo apt install -y git cmake build-essential unzip
```

## 프로그램 설치

- 설치 순서: Conda 환경 → Isaac Sim·PyTorch → Isaac Lab
- 환경 이름: `isaaclab`
- 기존 설치 환경: 버전 확인 후 재사용
- Isaac Sim 5.1.0: 기존 코드 재현용 고정 버전 / 공식 문서상 지원 종료

```bash
conda create -n isaaclab python=3.11 -y
conda activate isaaclab
python -m pip install --upgrade pip
python -m pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

cd "$HOME"
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
./isaaclab.sh --install
export ISAACLAB_PATH="$HOME/IsaacLab"
```

## 설치 확인

- 최초 실행: Isaac Sim 라이선스 안내 확인
- 새 터미널: Conda 활성화·`ISAACLAB_PATH` 재지정
- 확인 항목: 시뮬레이터 시작·오류 로그
- 종료: 확인 후 `Ctrl+C`

```bash
conda activate isaaclab
export ISAACLAB_PATH="$HOME/IsaacLab"
"$ISAACLAB_PATH/isaaclab.sh" -p "$ISAACLAB_PATH/scripts/tutorials/00_sim/create_empty.py" --headless
```

## 설치 기준

- [Isaac Sim 5.1.0 Python 설치](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)
- [Isaac Sim GPU 요구사항](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)
- [Isaac Lab 2.3.2 요구사항](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html)
- [Isaac Lab 2.3.2 pip 설치](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/pip_installation.html)
- [Isaac Lab 2.3.2 Quickstart](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/quickstart.html)
