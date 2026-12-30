"""얼굴 피부 기반 비접촉 심박 모니터링 - 단일 파일 버전.

설정 파일이나 모델 다운로드 없이 이 파일 하나로 실행합니다.
기본 설정은 아래 Config 클래스에 들어 있습니다.

Jetson (기존 NumPy/OpenCV 사용):
    python3 -m pip install scipy
    python3 heart_rate_single.py

일반 PC / 웹캠:
    python -m pip install numpy scipy opencv-python
    python heart_rate_single.py --camera webcam --backend cpu

카메라 없이 합성 신호 계산:
    python heart_rate_single.py --demo

키: R 초기화 / Space 일시 정지·재시작 / S CSV 저장 / Q 또는 Esc 종료
CuPy와 로컬 음성 안내는 선택 사항입니다.
Jetson에는 별도 opencv-python 설치 없이 JetPack의 OpenCV를 사용하세요.
교육용 추정값이며 실제 측정 정확도는 실행 기기에서 확인해야 합니다.
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
