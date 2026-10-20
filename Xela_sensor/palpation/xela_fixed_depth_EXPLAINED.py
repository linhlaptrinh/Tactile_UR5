#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 BẢN CHÚ GIẢI của xela_fixed_depth.py  —  ĐỌC ĐỂ HỌC, KHÔNG PHẢI ĐỂ CHẠY
================================================================================

FILE NÀY LÀ GÌ
  Toàn bộ code cần thiết để hiểu 100% `xela_fixed_depth.py`, gom vào MỘT file,
  mỗi đoạn kèm giải thích tiếng Việt về hai thứ:
     (a) CÚ PHÁP PYTHON  — dòng đó viết vậy nghĩa là gì
     (b) Ý ĐỒ KỸ THUẬT   — vì sao lại làm thế, nếu làm khác thì hỏng ở đâu

  File gốc `xela_fixed_depth.py` chỉ dài ~660 dòng, nhưng nó **đi mượn** rất
  nhiều thứ từ `xela_palpation.py` (đọc cảm biến, đọc pose robot, gửi lệnh
  chuyển động). Không hiểu mấy thứ mượn đó thì không thể hiểu file chính.
  Nên PHẦN 2 bên dưới chép nguyên văn những đoạn mượn quan trọng nhất ra đây.

CẢNH BÁO
  ĐỪNG CHẠY FILE NÀY. Nó là bản sao để đọc. Bản thật đang chạy robot là
  `xela_fixed_depth.py`. Nếu bạn sửa gì để thử nghiệm, hãy sửa bản thật,
  không sửa bản này — nếu không hai bản sẽ lệch nhau và bản chú giải thành
  sai lệch. Cuối file có chặn không cho chạy.

ĐỌC THEO THỨ TỰ NÀO
  PHẦN 0  Toàn cảnh: chương trình làm gì, từ đầu đến cuối
  PHẦN 1  Import: cái gì đến từ đâu, và trò `sys.path` để làm gì
  PHẦN 2  HẠ TẦNG MƯỢN: XelaReader, RobotPoseReader, move_until, send_movel...
  PHẦN 3  Hằng số riêng của file này
  PHẦN 4  class Recorder — đọc cảm biến và ghi log
  PHẦN 5  press_one — trái tim, một chu kỳ chạm hoàn chỉnh
  PHẦN 6  Hàm phụ: đặt tên file, kiểm tra tham số độ sâu
  PHẦN 7  main() — ráp tất cả lại
  PHẦN 8  Bảng tra cứu cú pháp Python đã dùng trong file

  Nếu mới đọc lần đầu: đọc PHẦN 0, rồi nhảy thẳng xuống PHẦN 5 (press_one) để
  nắm mạch chính, sau đó mới quay lại PHẦN 2 khi cần biết chi tiết.
"""

# =============================================================================
#  PHẦN 0 — TOÀN CẢNH: CHƯƠNG TRÌNH NÀY LÀM GÌ
# =============================================================================
#
# MỤC TIÊU
#   Điều khiển cánh tay robot UR5 mang một miếng cảm biến xúc giác XELA
#   (24 x 28 mm, 16 taxel) đi chạm vào nhiều điểm trên bề mặt quả phantom
#   silicon, mỗi điểm ấn sâu ĐÚNG một khoảng cố định (mặc định 2 mm), rồi ghi
#   lại phản hồi thô của cảm biến tại đáy lần ấn đó.
#
# KHÁC GÌ VỚI xela_palpation.py
#   xela_palpation.py:   ép tới khi TỔNG count đạt ngưỡng  -> LỰC cố định,
#                        ĐỘ SÂU thay đổi theo độ mềm mẫu vật
#   file này:            ép tới đúng một ĐỘ SÂU            -> ĐỘ SÂU cố định,
#                        lực là thứ mẫu vật trả lại
#   Hai cách trả lời hai câu hỏi khác nhau, không cái nào thay thế cái nào.
#
# MỘT ĐIỂM CHẠM GỒM 6 PHA, CHẠY TUẦN TỰ
#
#   1. transit   nhấc lên rồi di chuyển tới điểm "hover" (lơ lửng cách mặt
#                phantom ~10 mm). Nhấc lên trước vì đường đi của movej là
#                đường cong, không nhấc thì pad quệt vào phantom.
#
#   2. settle    đứng yên 3 giây rồi đo "baseline" = mức 0 của cảm biến tại
#                chính điểm này. Phải chờ vì pad có tính nhớt-đàn hồi: ngay
#                sau lần ép trước nó còn lún, đo sớm thì số liệu bị nhiễm.
#
#   3. approach  đi xuống chậm (8 mm/s) dọc trục Z của công cụ cho tới khi
#                cảm biến báo "đã chạm". Đây là MỘT lệnh movel liên tục, bị
#                cắt ngang giữa chừng, không phải đi từng bước nhỏ.
#
#   4. press     đi tiếp xuống (2 mm/s) tới đúng độ sâu đặt trước, tính từ
#                chỗ cảm biến vừa báo chạm.
#
#   5. hold      giữ nguyên 0.5 giây, lấy trung bình các mẫu cảm biến trong
#                khoảng đó -> đây chính là PHÉP ĐO.
#
#   6. retract   rút về điểm chạm, rồi rút tiếp ra điểm hover.
#
#   Xong 6 pha thì sang điểm tiếp theo, lặp lại.
#
# BA LUỒNG CHẠY SONG SONG (quan trọng, dễ nhầm)
#   Luồng A (thread nền): đọc websocket từ xela_server, cập nhật giá trị mới
#                         nhất của 16 taxel
#   Luồng B (thread nền): đọc socket TCP cổng 30003 của robot ở 125 Hz, cập
#                         nhật pose và tốc độ hiện tại
#   Luồng C (luồng chính): vòng lặp ~60 Hz, đọc giá trị mới nhất từ A và B,
#                         so ngưỡng, và gửi lệnh cho robot khi cần
#
#   A và B KHÔNG nói chuyện với nhau. Chúng chỉ gặp nhau ở luồng C, khi C đọc
#   cả hai cùng lúc rồi ghi chung một dòng vào file CSV.
#
# DỮ LIỆU RA
#   <tên>.csv          mọi lần poll (~60 Hz), đủ 6 pha, kèm độ sâu tức thời
#   <tên>_summary.csv  MỘT dòng cho mỗi lần ép: pose nào, độ sâu đặt, độ sâu
#                      đạt thật, 48 số thô tại đáy + 48 số baseline


# =============================================================================
#  PHẦN 1 — IMPORT
# =============================================================================

import argparse   # đọc tham số dòng lệnh (--depth 2, --check, ...)
import csv        # ghi file CSV
import os         # ghép đường dẫn, kiểm tra file tồn tại
import socket     # nói chuyện TCP với robot (dùng trong phần hạ tầng)
import struct     # giải mã gói nhị phân từ robot
import sys        # chỉnh sys.path
import threading  # tạo luồng nền + khoá
import time       # đo thời gian, ngủ

import numpy as np   # mọi phép toán mảng/vector
import pandas as pd  # đọc file CSV chứa danh sách pose

# `websocket` đến từ gói `websocket-client` (KHÔNG có trong requirements.txt,
# phải cài tay: pip install websocket-client). Đây là thư viện đọc dữ liệu
# XELA. Chỉ cần khi chạy thật, nên bọc try để bản chú giải này mở được kể cả
# khi máy chưa cài.
try:
    import websocket
except ImportError:
    websocket = None

# --- TRÒ sys.path: vì sao cần? ---------------------------------------------
#
# File này nằm ở Xela_sensor/palpation/, còn paths.py và pose_utils.py nằm ở
# thư mục gốc repo. Python chỉ tìm module trong các thư mục có trong sys.path,
# và mặc định sys.path KHÔNG chứa thư mục gốc repo. Nên phải tự thêm vào.
#
#   __file__                     đường dẫn tới chính file này
#   os.path.abspath(...)         đổi thành đường dẫn tuyệt đối
#   os.path.dirname(...)         lùi lên một cấp thư mục
#   dirname(dirname(_THIS_DIR))  lùi 2 cấp: palpation -> Xela_sensor -> repo
#   sys.path.insert(0, ...)      chèn vào ĐẦU danh sách (ưu tiên cao nhất)
#
# Dùng insert(0, ...) chứ không append() để chắc chắn lấy đúng file của repo,
# không bị trùng tên với thư viện nào đó cài sẵn trên máy.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, _THIS_DIR)

import paths  # noqa: E402  (import sau code là cố ý, phải chỉnh sys.path trước)

# Từ pose_utils lấy 4 thứ:
#   rotvec_to_matrix  đổi "rotation vector" (3 số) thành ma trận xoay 3x3
#   ur5_ik_near       động học ngược: pose -> góc 6 khớp, gần nghiệm cho trước
#   UR5_IK_SEED       nghiệm khởi đầu để ur5_ik_near bám theo
#   pose_str          format 6 số thành chuỗi "a,b,c,d,e,f" để nhét vào URScript
from pose_utils import (rotvec_to_matrix, ur5_ik_near, UR5_IK_SEED, pose_str,
                        A_approach_real, V_approach_real)

# TRONG BẢN THẬT, dòng dưới đây là nơi mượn toàn bộ hạ tầng:
#
#   from xela_palpation import (
#       XelaReader, SimXelaReader, RobotPoseReader, XelaStalled,
#       send_movej, send_movel, move_until, wait_until_settled, sleep_polling,
#       emergency_stop, select_host, check_poses,
#       N_TAXELS, CONTACT_PEAK_COUNTS, CONTACT_TOTAL_COUNTS,
#       MAX_PEAK_COUNTS, MAX_OVER_RANGE_POSES,
#       APPROACH_SPEED_MS, PRESS_SPEED_MS,
#       APPROACH_STEP_M, MAX_APPROACH_STEPS, STEP_M, MAX_PRESS_STEPS,
#       SETTLE_S, DWELL_S, LOG_HZ, TRANSIT_LIFT_M, RING_CHANGE_LIFT_M,
#       DATA_DIR)
#
# HỆ QUẢ QUAN TRỌNG CỦA VIỆC MƯỢN:
#   Đây là import BIẾN, không phải copy giá trị. Nên nếu bạn sửa
#   CONTACT_PEAK_COUNTS trong xela_palpation.py thì file này TỰ ĐỘNG dùng giá
#   trị mới. Ngược lại thì không: sửa ở file này không ảnh hưởng gì tới
#   xela_palpation.py. Phụ thuộc là một chiều.
#
# Trong bản chú giải này, thay vì import, PHẦN 2 chép nguyên văn code ra để
# bạn đọc được hết trong một file.


# =============================================================================
#  PHẦN 2 — HẠ TẦNG MƯỢN TỪ xela_palpation.py
# =============================================================================
# Đây là phần "nói chuyện với phần cứng". File chính chỉ ra lệnh ở mức cao;
# mọi thứ chạm tới socket, websocket, luồng nền đều nằm ở đây.

# --- 2.0 Các hằng số nền ----------------------------------------------------

XELA_WS_URL = "ws://127.0.0.1:5000"   # địa chỉ server XELA phát dữ liệu
N_TAXELS = 16                         # 4x4 taxel; mỗi taxel 3 trục -> 48 số

ROBOT_STATE_PORT = 30003   # robot PHÁT trạng thái 125 Hz ra cổng này (chỉ đọc)
ROBOT_CMD_PORT = 30002     # "secondary client": gửi chương trình URScript vào

# Vì sao tách hai cổng? Trên bộ điều khiển CB2 đời cũ, nếu ghi một chương
# trình `def ... end` vào cổng 30003 thì nó NGỪNG phát luồng trạng thái 125 Hz.
# Mất luồng đó là mất luôn khả năng biết robot đang ở đâu. Nên lệnh đi cổng
# 30002, còn 30003 chỉ để đọc.

# --- Phát hiện luồng cảm biến chết ---
XELA_STALE_S = 2.0    # 2 giây không có gói tin nào -> coi như chết
XELA_FROZEN_S = 5.0   # có gói tin nhưng giá trị y hệt nhau 5 giây -> cũng chết

# Vì sao cần cả hai? "Không có gói" và "có gói nhưng số đóng băng" là hai kiểu
# hỏng khác nhau: cái đầu là server chết, cái sau là server sống nhưng CAN bus
# đã ngừng. Nhìn vào màn hình thì "số đóng băng" trông y hệt "không ai chạm
# vào cảm biến" — nên phải phát hiện bằng code, không thể bằng mắt.


class XelaStalled(RuntimeError):
    """Luồng XELA không còn đáng tin giữa chừng.

    CÚ PHÁP: kế thừa RuntimeError để có thể `raise XelaStalled(...)` và bắt
    bằng `except XelaStalled:`. Tạo lớp lỗi RIÊNG (thay vì dùng RuntimeError
    trống) để chỗ bắt lỗi phân biệt được "cảm biến chết" với mọi lỗi khác —
    cảm biến chết thì phải DỪNG KHẨN CẤP, lỗi khác thì không nhất thiết.
    """


# --- 2.1 XelaReader: đọc cảm biến XELA qua websocket ------------------------

class XelaReader:
    """Giữ mẫu XELA mới nhất, dạng mảng phẳng 48 phần tử:
    x0,y0,z0, x1,y1,z1, ... x15,y15,z15
    """

    def __init__(self, url=XELA_WS_URL, sensor_key="1"):
        self._url, self._key = url, sensor_key
        # threading.Lock = "khoá". Hai luồng cùng đụng vào self._latest sẽ gây
        # dữ liệu rách (luồng này đọc nửa chừng thì luồng kia ghi đè). Khoá bảo
        # đảm mỗi lúc chỉ một luồng vào vùng được bảo vệ.
        self._lock = threading.Lock()
        self._latest = None          # (thời điểm nhận, mảng 48 số)
        self._ws = None
        self.error = None
        # Sổ ghi để phát hiện "giá trị đóng băng"
        self._seen = None
        self._t_change = time.time()

    def _on_message(self, ws, message):
        """Hàm callback — thư viện websocket TỰ GỌI mỗi khi có gói tin mới.

        Nó chạy trong LUỒNG NỀN, không phải luồng chính. Đó là lý do phải có
        khoá ở dòng cuối.
        """
        t = time.time()
        try:
            # Gói tin là JSON. json.loads đổi chuỗi -> dict Python.
            # [self._key] lấy cảm biến số "1" (file cấu hình đặt id = 3 nhưng
            # server đánh số cảm biến thứ nhất là "1").
            # s["data"] là chuỗi hex ngăn cách bởi dấu phẩy, ví dụ "1a2f,0b3c,..."
            # int(v, 16) đổi từng chuỗi hex sang số nguyên (cơ số 16).
            import json
            s = json.loads(message)[self._key]
            vals = np.array([int(v, 16) for v in s["data"].split(",")],
                            dtype=float)
        except Exception:
            # Nuốt lỗi và bỏ qua gói hỏng. Một gói lỗi không đáng làm sập cả
            # phiên đo đang chạy trên robot thật.
            return
        if vals.size != 3 * N_TAXELS:
            return                    # gói sai kích thước -> bỏ
        with self._lock:              # `with` tự khoá khi vào, tự mở khi ra
            self._latest = (t, vals)  # GHI ĐÈ, không phải hàng đợi

    # ^^^ ĐIỂM QUAN TRỌNG: _latest là "giá trị mới nhất", không phải hàng đợi.
    #     Cảm biến chạy tới 500 Hz, luồng chính chỉ đọc 60 Hz -> khoảng 8/9
    #     khung bị ghi đè và mất. Với mục đích hiện tại thì không sao (quyết
    #     định dừng ép chỉ cần giá trị mới nhất), nhưng nếu sau này cần phân
    #     tích tần số cao thì phải đổi chỗ này thành hàng đợi.

    def _on_error(self, ws, error):
        self.error = error

    def start(self):
        """Mở websocket trong một LUỒNG NỀN."""
        self._ws = websocket.WebSocketApp(
            self._url, on_message=self._on_message, on_error=self._on_error)
        # daemon=True: khi chương trình chính kết thúc, luồng này bị giết theo,
        # không treo chương trình. Nếu để False, Ctrl-C sẽ không thoát được.
        threading.Thread(target=self._ws.run_forever, daemon=True).start()

    def latest(self):
        """Đọc thô, không kiểm tra gì."""
        with self._lock:
            return self._latest

    def sample(self):
        """Đọc CÓ KIỂM TRA. Ném XelaStalled nếu luồng đã chết.

        Đây là hàm mà toàn bộ code còn lại dùng. Mọi lần đọc đều đi qua đây,
        nên mọi lần đọc đều kiểm tra luồng còn sống — không cần nhớ kiểm tra
        thủ công ở từng chỗ.
        """
        got = self.latest()
        if got is None:
            return None
        recv_t, vals = got
        now = time.time()
        if now - recv_t > XELA_STALE_S:
            raise XelaStalled(f"no XELA message for {now - recv_t:.1f}s")
        # np.array_equal: so sánh TOÀN BỘ mảng, trả về một True/False duy nhất.
        # (Dùng `vals == self._seen` sẽ trả về mảng 48 True/False, và `if` trên
        # mảng đó sẽ báo lỗi — lỗi kinh điển khi mới dùng numpy.)
        if self._seen is not None and np.array_equal(vals, self._seen):
            if now - self._t_change > XELA_FROZEN_S:
                raise XelaStalled(
                    f"XELA values frozen for {now - self._t_change:.1f}s")
        else:
            self._seen = vals.copy()   # .copy() vì nếu không, _seen và vals
            self._t_change = now       # sẽ trỏ cùng một mảng -> so sánh vô nghĩa
        return vals

    def wait_for_data(self, timeout=5.0):
        """Chờ gói đầu tiên. Ném lỗi nếu quá hạn — kèm gợi ý sửa."""
        t0 = time.time()
        while self.latest() is None:
            if self.error is not None:
                raise RuntimeError(f"XELA websocket error: {self.error}")
            if time.time() - t0 > timeout:
                raise TimeoutError(
                    "No data from XELA server - is it running with "
                    "--ip 0.0.0.0 and the sensor triggered "
                    "(cansend can0 203#07.00)?")
            time.sleep(0.05)

    def stop(self):
        if self._ws is not None:
            self._ws.close()


class SimXelaReader:
    """Cảm biến GIẢ, dùng khi thử chuyển động trong mô phỏng URSim.

    Trả về mức nền cố định + nhiễu nhỏ. Nhiễu KHÔNG phải cho đẹp: bộ phát hiện
    "giá trị đóng băng" ở trên sẽ coi một mảng hằng số tuyệt đối là luồng chết
    và ném lỗi sau 5 giây. Thêm nhiễu để nó không báo động nhầm.

    LƯU Ý: nó không bao giờ giả lập tín hiệu CHẠM. Nên chạy trong URSim mà
    không có cờ --motion-only thì mọi pose đều báo no_contact.
    """

    def __init__(self):
        self._rng = np.random.default_rng(0)   # seed 0 -> kết quả lặp lại được
        self._base = np.full(3 * N_TAXELS, 20000.0)
        self._base[2::3] = 28000.0             # riêng trục Z có mức nền khác

    def start(self): pass
    def wait_for_data(self, timeout=5.0): pass
    def latest(self): return (time.time(), self.sample())
    def stop(self): pass

    def sample(self):
        return self._base + self._rng.normal(0, 3, 3 * N_TAXELS)


# --- 2.2 RobotPoseReader: đọc vị trí robot từ luồng 125 Hz ------------------
#
# Bảng dưới đây là chỗ DỄ GÂY TAI NẠN NHẤT trong cả dự án.
#
# Robot phát ra một gói nhị phân gồm toàn số thực 8 byte. Pose nằm ở đâu trong
# gói đó thì TUỲ ĐỜI BỘ ĐIỀU KHIỂN. Đọc sai vị trí không cho ra "số hơi sai" —
# nó cho ra một con số hoàn toàn khác, mà sau đó được dùng để DỰNG LỆNH DI
# CHUYỂN. Đã có lần giá trị sai làm cánh tay lao về gốc toạ độ của đế robot.
#
# Nên: chỉ chấp nhận kích thước gói đã ĐO THỰC TẾ, gặp kích thước lạ thì TỪ
# CHỐI chứ không đoán.
_LAYOUTS = {
    812:  {"pose": slice(73, 79), "speed": slice(79, 85)},   # CB2 thật
    1220: {"pose": slice(55, 61), "speed": slice(61, 67)},   # URSim e-series
}
# CÚ PHÁP: slice(73, 79) là đối tượng "lát cắt", dùng được như vals[73:79].
# Lưu nó trong dict để chọn lát cắt lúc chạy thay vì viết cứng trong code.


class UnknownPacketLayout(RuntimeError):
    """Kích thước gói không có trong bảng đã đo."""


def _layout_for(total_bytes):
    try:
        return _LAYOUTS[total_bytes]
    except KeyError:
        raise UnknownPacketLayout(
            f"realtime packet is {total_bytes} bytes, which is not in the "
            f"measured layout table {sorted(_LAYOUTS)}.")


class RobotPoseReader(threading.Thread):
    """Pose TCP + tốc độ dài, lấy từ luồng realtime 125 Hz.

    CÚ PHÁP: kế thừa threading.Thread. Chỉ cần định nghĩa run(), rồi gọi
    .start() là Python tự chạy run() trong luồng nền. Khác với XelaReader ở
    trên (tự tạo Thread thủ công) — hai kiểu đều được, đây là kiểu cổ điển hơn.
    """

    def __init__(self, host):
        super().__init__(daemon=True)   # phải gọi __init__ của lớp cha
        self.host = host
        self._lock = threading.Lock()
        self._pose = None
        self._speed = 0.0
        self._sock = None
        self._stop = threading.Event()  # "cờ" an toàn giữa các luồng
        self._packet_size = None
        self.error = None

    def connect(self):
        self._sock = socket.create_connection((self.host, ROBOT_STATE_PORT),
                                              timeout=5.0)

    def run(self):
        """Vòng lặp chạy trong luồng nền cho tới khi bị bảo dừng."""
        buf = b""        # b"" = chuỗi BYTE rỗng (khác "" là chuỗi ký tự)
        try:
            while not self._stop.is_set():
                chunk = self._sock.recv(4096)
                if not chunk:
                    break                  # phía kia đóng kết nối
                buf += chunk

                # TCP không bảo toàn ranh giới gói tin: một lần recv có thể
                # trả về nửa gói, hoặc hai gói rưỡi. Nên phải tự gom đệm rồi
                # cắt ra từng gói hoàn chỉnh. Đây là mẫu code chuẩn khi làm
                # việc với giao thức nhị phân trên TCP.
                while len(buf) >= 4:
                    # 4 byte đầu là độ dài gói, kiểu int big-endian.
                    # "!i" : ! = big-endian (thứ tự byte mạng), i = int 4 byte
                    size = struct.unpack("!i", buf[:4])[0]
                    if size <= 0 or len(buf) < size:
                        break              # chưa đủ một gói -> chờ thêm
                    packet, buf = buf[:size], buf[size:]   # cắt gói ra khỏi đệm
                    n = (size - 4) // 8    # còn lại bao nhiêu số thực 8 byte
                    # f"!{n}d" : n số thực 8 byte, big-endian
                    vals = struct.unpack(f"!{n}d", packet[4:4 + n * 8])
                    try:
                        layout = _layout_for(size)
                    except UnknownPacketLayout as e:
                        self.error = e
                        break
                    if n < layout["speed"].stop:
                        continue
                    pose = np.array(vals[layout["pose"]])
                    v = np.array(vals[layout["speed"]])

                    # BA PHÉP KIỂM TRA TỈNH TÁO, vì giải mã sai không tự lộ ra:
                    #   - UR5 với không tới 2 m
                    #   - vector xoay không thể dài quá pi
                    #   - pose toàn số 0 là dấu hiệu đặc trưng của layout sai,
                    #     và nó lọt qua mọi phép kiểm tra khoảng giá trị
                    if (np.max(np.abs(pose[:3])) > 2.0
                            or np.linalg.norm(pose[3:]) > np.pi + 1e-3
                            or np.allclose(pose, 0.0)):
                        self.error = ValueError(
                            f"implausible TCP pose from a {size}-byte packet")
                        break
                    with self._lock:
                        self._pose = pose
                        # Tốc độ dài = độ dài vector vận tốc 3 chiều đầu
                        self._speed = float(np.linalg.norm(v[:3]))
                        self._packet_size = size
        except Exception as e:
            # Không để lỗi làm chết luồng im lặng. Lưu lại để luồng chính đọc
            # và quyết định dừng.
            self.error = e

    def latest(self):
        with self._lock:
            # .copy() để bên ngoài không sửa được mảng nội bộ
            return (None if self._pose is None else self._pose.copy(),
                    self._speed)

    def stop_reading(self):
        self._stop.set()          # bật cờ -> vòng while trong run() thoát
        try:
            self._sock.close()    # đóng socket để recv() đang chờ bật ra ngay
        except Exception:
            pass


# --- 2.3 Hằng số chuyển động ------------------------------------------------

APPROACH_SPEED_MS = 0.008   # 8 mm/s khi đi tìm chạm
PRESS_SPEED_MS = 0.002      # 2 mm/s khi đã chạm (chậm để không ép quá đà)
MOVE_ACCEL = 0.1

APPROACH_STEP_M = 0.0005    # 0.5 mm — xem ghi chú bên dưới
STEP_M = 0.0002             # 0.2 mm
MAX_APPROACH_STEPS = 40     # 40 x 0.5 mm = 20 mm trần hành trình tìm chạm
MAX_PRESS_STEPS = 90        # 90 x 0.2 mm = 18 mm trần hành trình ép

# CẠM BẪY DỄ HIỂU NHẦM:
#   Hai hằng "STEP" ở trên KHÔNG phải là bước đi thật. Chuyển động là MỘT lệnh
#   movel liên tục. Hai số này chỉ dùng để TÍNH ĐIỂM ĐÍCH XA (số bước x độ dài
#   bước), tức là trần hành trình. Tên gọi là di sản từ phiên bản cũ từng đi
#   từng bước rời rạc — bản đó mất ~1 giây mỗi bước vì phải chờ socket, nên ép
#   12 mm mất cả phút và cánh tay giật cục.

SEND_SLEEP_S = 1.0        # BẮT BUỘC ~1 s: để 0.5 s thì CB2 âm thầm bỏ lệnh
SETTLE_TIMEOUT_S = 2.0
SETTLE_SPEED_MS = 0.01    # dưới 10 mm/s thì coi như robot đã đứng yên
SETTLE_S = 3.0            # chờ bao lâu trước khi đo baseline
DWELL_S = 0.5             # giữ bao lâu ở đáy lần ép
LOG_HZ = 60               # nhịp vòng lặp chính: đọc, so ngưỡng, ghi log

TRANSIT_LIFT_M = 0.05       # nhấc 50 mm khi đi trong cùng một vòng
RING_CHANGE_LIFT_M = 0.09   # nhấc 90 mm khi đổi vòng (cú vung lớn hơn)

CONTACT_PEAK_COUNTS = 100   # taxel mạnh nhất phải đạt ngần này
CONTACT_TOTAL_COUNTS = 350  # VÀ tổng cả pad phải đạt ngần này
# Vì sao cần cả hai điều kiện? Nhiễu nền của một taxel khoảng 25 count, nên
# 100 là gấp 4 lần nhiễu. Nhưng nếu chỉ xét đỉnh thì nhiễu trôi rải đều trên
# 16 taxel cũng có thể làm một taxel vọt lên. Điều kiện tổng loại trường hợp đó.

MAX_PEAK_COUNTS = 2200      # một taxel chạm trần -> dừng ép ngay (an toàn)
MAX_OVER_RANGE_POSES = 3    # 3 pose liên tiếp chạm trần -> dừng cả phiên

DATA_DIR = os.path.join(_THIS_DIR, "data")


# --- 2.4 Gửi lệnh cho robot: URScript qua socket thô -------------------------
#
# Không dùng SDK nào cả. Ta tự viết chuỗi chương trình URScript rồi đẩy thẳng
# vào socket. Robot nhận được chương trình mới thì THAY THẾ chương trình đang
# chạy — chính đặc tính này cho phép ta cắt ngang một lệnh movel giữa chừng.

def start_movel(host, pose, v, a=MOVE_ACCEL):
    """Khởi động một movel và TRẢ VỀ SOCKET CÒN MỞ.

    Cố ý không đóng socket ở đây. Đóng sớm thì CB2 âm thầm bỏ lệnh — đó chính
    là lý do bản cũ phải ngủ ~1 giây sau mỗi lần gửi. Ở đây bên gọi giữ socket
    mở suốt thời gian chuyển động nên lệnh luôn được chốt.
    """
    script = (f"def press_move():\n"
              f"  movel(p[{pose_str(pose)}], a={a}, v={v})\n"
              f"end\npress_move()\n")
    sk = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sk.settimeout(5.0)
    sk.connect((host, ROBOT_CMD_PORT))
    sk.sendall(script.encode("ascii"))
    return sk


def soft_stop(host, decel=0.5):
    """Giảm tốc dừng chuyển động đang chạy.

    Gửi một chương trình vào cổng 30002 sẽ THAY THẾ chương trình đang chạy —
    đó là cơ chế làm cho hàm này cắt ngang được một movel.
    """
    try:
        sk = socket.create_connection((host, ROBOT_CMD_PORT), timeout=2.0)
        sk.sendall(f"def hstop():\n  stopl({decel})\nend\nhstop()\n".encode())
        time.sleep(0.15)
        sk.close()
        return True
    except Exception as e:
        print(f"  [ERROR] could not stop: {e}")
        return False


def send_movel(host, pose, poll=None):
    """Gửi một movel kiểu "bắn rồi quên"."""
    # LƯU Ý: tên hàm KHÔNG có gạch dưới đầu. Bộ phân tích cú pháp PolyScope 1.x
    # trên CB2 âm thầm từ chối các tên như `_step` — chương trình đơn giản là
    # không chạy, và KHÔNG báo lỗi gì cả.
    script = (f"def press_step():\n"
              f"  movel(p[{pose_str(pose)}], a={A_approach_real}, "
              f"v={V_approach_real})\n"
              f"end\npress_step()\n")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect((host, ROBOT_CMD_PORT))
    s.sendall(script.encode("ascii"))
    sleep_polling(SEND_SLEEP_S, poll)   # vừa chờ vừa ghi log
    s.close()


def send_movej(host, q, a=0.5, v=0.4, poll=None):
    """Di chuyển tới một bộ GÓC KHỚP cho trước.

    Vì sao movej (góc khớp) chứ không movel (toạ độ)? Vì movel để bộ điều khiển
    tự chọn nghiệm động học ngược, mà nó có thể chọn nghiệm khác với nghiệm ta
    đã kiểm tra offline. Ngày 2026-08-06 bộ điều khiển đã chọn một nghiệm vi
    phạm giới hạn khớp ngay ở pose thứ hai của một lưới đã kiểm tra sạch.
    Ra lệnh bằng góc khớp là loại bỏ quyền tự chọn đó: kiểm cái gì thì chạy cái đó.
    """
    script = (f"def transit():\n"
              f"  movej([{pose_str(q)}], a={a}, v={v})\n"
              f"end\ntransit()\n")
    sk = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sk.settimeout(5.0)
    sk.connect((host, ROBOT_CMD_PORT))
    sk.sendall(script.encode("ascii"))
    sleep_polling(SEND_SLEEP_S, poll)
    sk.close()


def emergency_stop(host):
    """Dừng khẩn cấp bằng phần mềm.

    LƯU Ý AN TOÀN: đây KHÔNG phải nút dừng khẩn cấp thật. Nó cần mạng thông,
    bộ điều khiển còn phản hồi, và tiến trình Python còn sống. Nút đỏ vật lý
    trên teach pendant mới là thứ cắt nguồn động cơ.
    """
    try:
        s = socket.create_connection((host, ROBOT_STATE_PORT), timeout=2.0)
        s.sendall(b"def estop():\n  stopl(2.5)\nend\nestop()\n")
        time.sleep(0.5)
        s.close()
        return True
    except Exception as e:
        print(f"  [ERROR] could not send stop: {e}")
        return False


# --- 2.5 Chờ đợi có ích: vừa chờ vừa ghi log --------------------------------

def sleep_polling(duration_s, poll=None, hz=LOG_HZ):
    """Như time.sleep() nhưng gọi poll() liên tục trong lúc chờ.

    Vì sao không dùng thẳng time.sleep()? Vì trong lúc chờ, cảm biến vẫn đang
    phát dữ liệu và robot vẫn đang chuyển động. time.sleep() sẽ tạo ra một
    khoảng trống trong file log. Hàm này chia nhỏ giấc ngủ và ghi log suốt.
    """
    if poll is None:
        time.sleep(duration_s)
        return
    end = time.time() + duration_s
    while time.time() < end:
        poll()
        # max(0.0, ...) để không truyền số âm vào sleep ở vòng cuối
        time.sleep(min(1.0 / hz, max(0.0, end - time.time())))


def wait_until_settled(reader, timeout=SETTLE_TIMEOUT_S, poll=None):
    """Chờ tới khi robot đứng yên (tốc độ <= 10 mm/s)."""
    t0 = time.time()
    time.sleep(0.05)   # cho robot kịp bắt đầu chuyển động trước khi hỏi
    while True:
        if poll is not None:
            poll()
        _, speed = reader.latest()
        if speed is not None and speed <= SETTLE_SPEED_MS:
            return True
        if time.time() - t0 > timeout:
            return False
        time.sleep(0.01)

# CẠM BẪY ĐÃ BIẾT của hàm trên:
#   Ngưỡng "đứng yên" là 10 mm/s, nhưng tốc độ ép là 2 mm/s — THẤP HƠN ngưỡng.
#   Nghĩa là trong lúc ép, hàm này luôn tưởng robot đã đứng yên. Vì vậy
#   move_until (bên dưới) KHÔNG dùng được cách này để biết chuyển động đã xong,
#   và phải dựa vào predicate hoặc timeout.


# --- 2.6 move_until: trái tim của mọi chuyển động có điều kiện --------------

def move_until(host, reader, target_pose, v, predicate, poll, timeout_s):
    """Chạy MỘT lệnh movel, liên tục gọi predicate(), dừng ngay khi nó báo.

    Trả về (trigger, reached_end):
      trigger      giá trị predicate trả về khi dừng, hoặc None nếu không dừng
      reached_end  True nếu không có predicate nào kích hoạt

    ĐÂY LÀ Ý TƯỞNG TRUNG TÂM CỦA CẢ CHƯƠNG TRÌNH:
      Thay vì "đi 0.2 mm -> dừng -> đo -> quyết định -> đi tiếp" (chậm, giật),
      ta ra lệnh đi tới một điểm RẤT XA, rồi vừa đi vừa đo, hễ đủ điều kiện thì
      bắn lệnh stopl() cắt ngang. Chuyển động mượt, và sai số vượt quá chỉ còn
      bằng "độ trễ phát hiện x tốc độ" chứ không phải bằng độ dài một bước.

    CÚ PHÁP: `predicate` là một HÀM được truyền vào như tham số. Python cho
    phép làm vậy vì hàm cũng là một giá trị. Bên gọi định nghĩa điều kiện dừng
    của riêng mình (chạm? đủ sâu? quá tải?) mà không cần sửa hàm này.
    """
    sk = start_movel(host, target_pose, v)
    t0 = time.time()
    trigger, moved = None, False
    try:
        while True:
            poll()                 # ghi một dòng log
            trig = predicate()     # hỏi: đã đủ điều kiện dừng chưa?
            if trig:               # bất kỳ giá trị "thật" nào cũng là dừng
                trigger = trig
                soft_stop(host)
                break
            _, speed = reader.latest()
            if speed is not None:
                if speed > SETTLE_SPEED_MS:
                    moved = True   # đã thực sự nhúc nhích
                elif moved and time.time() - t0 > 0.5:
                    break          # đã đi, rồi dừng -> chuyển động kết thúc
            if time.time() - t0 > timeout_s:
                soft_stop(host)
                break
            time.sleep(1.0 / LOG_HZ)   # nhịp 60 Hz
    finally:
        # `finally` chạy DÙ CÓ LỖI hay không. Luôn đóng socket, nếu không sẽ
        # rò rỉ kết nối sau mỗi lần ép.
        try:
            sk.close()
        except Exception:
            pass
    # Chờ giảm tốc xong rồi mới cho bên gọi đọc pose, nếu không họ sẽ đọc được
    # vị trí lúc còn đang trôi.
    wait_until_settled(reader, timeout=2.0, poll=poll)
    return trigger, (trigger is None)


def select_host():
    """Hỏi chạy mô phỏng hay robot thật."""
    from pose_utils import REAL_HOST, SIM_HOST
    while True:
        m = input("Select mode ('sim' or 'real'): ").strip().lower()
        if m == "sim":
            return SIM_HOST
        if m == "real":
            return REAL_HOST
        print("Invalid input. Please type 'sim' or 'real'.")


def check_poses(poses, press_mm=12.0):
    """Kiểm tra offline: không robot, không mô phỏng, không cảm biến.

    (Bản thật dài ~80 dòng, ở đây chỉ tóm tắt vì nó không nằm trong mạch chính.)

    Nó giải động học ngược cho từng pose và kiểm tra ba thứ:
      1. pose có với tới được không
      2. có với tới được khi đã ấn sâu thêm press_mm không
      3. góc khớp có vượt +/-360 độ không (xoắn cáp cảm biến)

    Điểm tinh tế: ur5_ik_near KHÔNG tự ép giới hạn khớp — nó chỉ tìm nghiệm
    gần nghiệm khởi đầu nhất. Nối chuỗi nghiệm quanh một vòng tròn làm góc
    tích luỹ dần, nên một lưới có thể "với tới được" theo từng pose mà vẫn làm
    khớp J6 quay quá giới hạn. Trên lưới 36 pose thô, J6 từng chạy tới -1402 độ.
    """
    raise NotImplementedError("Xem bản thật trong xela_palpation.py")


# =============================================================================
#  PHẦN 3 — HẰNG SỐ RIÊNG CỦA xela_fixed_depth.py
# =============================================================================

# --- ĐỘ SÂU ÉP — CHỖ SỬA CHÍNH ---
#
# Đây là TOÀN BỘ tiêu chí dừng ép: ép tới độ sâu này bất kể cảm biến đọc ra
# bao nhiêu. Trần count bên dưới là chốt an toàn, không phải mục tiêu.
#
# Cho nhiều giá trị thì sẽ dừng-giữ-ghi ở từng mức trong CÙNG một lần tiếp cận
# (nông trước, sâu sau), rồi mới rút ra một lần.
#   --depth 2        hoặc      --depths 1,2,3
#
# Lưu ý khi dùng nhiều mức: pad có tính nhớt, nên số đo ở 3 mm sau khi đã giữ
# ở 1 và 2 mm KHÔNG giống hệt với ép thẳng một mạch tới 3 mm. Cần so sánh
# nghiêm ngặt thì mỗi lần chạy một mức.
PRESS_DEPTHS_MM = [2.0]

# "ĐỘ SÂU" ĐƯỢC TÍNH TỪ ĐÂU — điểm khoa học quan trọng nhất của file này
#
#   Mốc 0 là chỗ CẢM BIẾN BÁO CHẠM, không phải mặt phẳng bề mặt danh nghĩa.
#   Để kích ngưỡng (100 đỉnh / 350 tổng) thì pad đã phải lún vào silicon một
#   chút rồi. Mẫu càng mềm càng phải lún sâu mới đạt cùng số count, nên phần
#   "lún ẩn" này KHÁC NHAU giữa các mẫu vật.
#
#   Hệ quả: "2 mm" không phải cùng một độ lún tuyệt đối khi so mẫu cứng với
#   mẫu mềm. Điều này không ảnh hưởng tính lặp lại trên CÙNG một mẫu. Và file
#   summary có ghi contact_peak, contact_total, approach_travel_mm để bạn định
#   lượng được phần lún ẩn đó thay vì phải giả định.

# --- SỐ LẦN LẶP MỖI ĐIỂM ---
# Mỗi lần lặp là một chu kỳ ĐẦY ĐỦ: settle -> approach -> press -> retract.
# Mỗi lần tự đo baseline mới và tự dò chạm lại, nên chúng là các phép đo ĐỘC
# LẬP chứ không phải một lần ép được lấy mẫu hai lần.
REPEATS = 1

DEPTH_TOL_MM = 0.05   # tới gần đích chừng này thì coi như đã tới

# Trần hành trình tuyệt đối (~18 mm). Ép 1-3 mm thì không bao giờ chạm tới.
# Nó ở đây để một lần ép bị lỗi đo độ sâu vẫn không thể lao vào vô hạn.
HARD_TRAVEL_CAP_MM = MAX_PRESS_STEPS * STEP_M * 1000.0

OUT_DIR = os.path.join(DATA_DIR, "fixed_depth")

# --- Tên cột của hai file CSV ---
#
# CÚ PHÁP: đây là "list comprehension" lồng hai vòng for. Đọc từ trái sang:
#   for i in range(16)  -> vòng NGOÀI
#   for ax in (x, y, z) -> vòng TRONG
# Kết quả: raw_x0, raw_y0, raw_z0, raw_x1, ... raw_z15  (48 tên)
# Thứ tự này khớp đúng với thứ tự 48 số mà cảm biến trả về.
RAW_HEAD = [f"raw_{ax}{i}" for i in range(N_TAXELS) for ax in ("x", "y", "z")]
BASE_HEAD = [f"base_{ax}{i}" for i in range(N_TAXELS) for ax in ("x", "y", "z")]

TRAJ_HEAD = ["t", "pose", "rep", "phase", "depth_mm", "target_mm",
             "peak_counts", "total_counts", "speed",
             "px", "py", "pz", "rx", "ry", "rz"] + RAW_HEAD

SUMMARY_HEAD = ["pose", "rep", "strip", "depth_target_mm", "depth_actual_mm",
                "reason", "peak_counts", "total_counts", "n_live_taxels",
                "contact_peak", "contact_total", "approach_travel_mm",
                "contact_x", "contact_y", "contact_z",
                "press_x", "press_y", "press_z",
                "rx", "ry", "rz"] + RAW_HEAD + BASE_HEAD


# =============================================================================
#  PHẦN 4 — class Recorder: đọc cảm biến và ghi log
# =============================================================================

class Recorder:
    """Đọc cảm biến theo kiểu TRỪ BASELINE, cộng với việc ghi file quỹ đạo.

    Đây là nơi dữ liệu thô 48 số được biến thành hai con số có nghĩa:
    `peak` (taxel bị đè mạnh nhất) và `total` (phản hồi cả miếng pad).
    """

    def __init__(self, xela, reader, rows):
        # Gán nhiều biến trên một dòng. Đây là "tuple unpacking": vế phải tạo
        # một tuple 3 phần tử, vế trái rã nó ra.
        self.xela, self.reader, self.rows = xela, reader, rows
        self.baseline = None    # mảng 48 số đo lúc pad ở trong không khí
        self.pose_i = 0         # đang ở pose thứ mấy (để ghi vào log)
        self.rep = 0            # lần lặp thứ mấy tại pose đó
        self.phase = "init"     # tên pha hiện tại, ghi vào mỗi dòng log
        self.origin = None      # toạ độ TCP lúc chạm = mốc 0 của độ sâu
        self.target_mm = 0.0    # độ sâu đang nhắm tới

    def read(self):
        """Trả về (counts48, delta48, peak, total), hoặc toàn None.

        ĐÂY LÀ NƠI DUY NHẤT DỮ LIỆU CẢM BIẾN ĐƯỢC "SO SÁNH".
        """
        vals = self.xela.sample()         # 48 số thô tại thời điểm hiện tại
        if vals is None:
            return None, None, None, None
        if self.baseline is None:
            # Chưa đo baseline thì không thể tính gì có nghĩa
            return vals, None, None, None

        d = vals - self.baseline   # numpy trừ từng phần tử, không cần vòng for
        dz = d[2::3]               # <- XEM GIẢI THÍCH NGAY BÊN DƯỚI
        return vals, d, float(dz.max()), float(np.abs(dz).sum())

    # GIẢI THÍCH `d[2::3]` — cú pháp lát cắt của Python: [bắt_đầu:kết_thúc:bước]
    #   bắt đầu = 2, kết thúc = bỏ trống (tới hết), bước = 3
    #   -> lấy phần tử thứ 2, 5, 8, 11, ... tức mọi phần tử thứ 3 kể từ index 2
    #
    #   Mảng 48 số xếp theo thứ tự x0,y0,z0, x1,y1,z1, ...
    #   index:              0  1  2   3  4  5   6  7  8 ...
    #   nên index 2,5,8,... CHÍNH LÀ các thành phần Z của 16 taxel.
    #   Z là lực ép vuông góc — thứ duy nhất ta quan tâm. X và Y là lực trượt
    #   ngang, bị bỏ qua trong phép đo này.
    #
    #   peak  = dz.max()         taxel bị đè mạnh nhất (1 con số)
    #   total = |dz|.sum()       tổng phản hồi cả 16 taxel
    #   Dùng trị tuyệt đối cho tổng vì một vài taxel có thể cho giá trị âm khi
    #   pad bị uốn cong, và ta muốn cộng độ lớn chứ không để chúng triệt tiêu.

    def depth_mm(self):
        """Hiện tại đã đi sâu hơn điểm chạm bao nhiêu milimét."""
        if self.origin is None:
            return 0.0          # chưa chạm thì chưa có mốc
        pose, _ = self.reader.latest()
        if pose is None:
            return 0.0
        # np.linalg.norm = độ dài vector = khoảng cách Euclid giữa hai điểm.
        # x1000 để đổi mét sang milimét.
        return float(np.linalg.norm(np.array(pose[:3]) - self.origin)) * 1000.0

    def log(self):
        """Ghi MỘT dòng vào bộ nhớ đệm quỹ đạo. Được gọi ~60 lần/giây."""
        vals, _, peak, total = self.read()
        if vals is None:
            return None, None
        pose, speed = self.reader.latest()
        if pose is None:
            return peak, total

        # Gom một dòng bằng cách NỐI ba danh sách lại.
        # f"{x:.6f}" = định dạng số thực 6 chữ số thập phân.
        # "" if peak is None else ... = toán tử ba ngôi: để ô trống khi chưa có
        # baseline, thay vì ghi chữ "None" vào file CSV.
        self.rows.append(
            [f"{time.time():.6f}", self.pose_i, self.rep, self.phase,
             f"{self.depth_mm():.3f}", f"{self.target_mm:.2f}",
             "" if peak is None else f"{peak:.0f}",
             "" if total is None else f"{total:.0f}",
             f"{speed:.6f}"]
            + [f"{v:.6f}" for v in pose]    # 6 số pose
            + [f"{v:.0f}" for v in vals])   # 48 số thô
        return peak, total

    # Ở ĐÂY CÓ MỘT THỦ THUẬT ĐÁNG CHÚ Ý:
    #   Hàm log này được truyền vào mọi chỗ chờ đợi dưới tên `poll`
    #   (sleep_polling(..., poll=rec.log), move_until(..., rec.log)).
    #   Nghĩa là: mọi khoảnh khắc chương trình đang CHỜ, nó đồng thời đang GHI.
    #   Nhờ vậy file quỹ đạo không có khoảng trống nào, kể cả lúc đang chờ
    #   robot di chuyển.

    def take_baseline(self, seconds=0.5):
        """Đo mức 0 của cảm biến: trung bình các mẫu trong 0.5 giây."""
        buf, end = [], time.time() + seconds
        while time.time() < end:
            v = self.xela.sample()
            if v is not None:
                buf.append(v)
            time.sleep(0.005)   # 200 Hz, nhanh hơn nhịp log để lấy nhiều mẫu
        if len(buf) < 5:
            return False        # quá ít mẫu -> coi như hỏng
        # np.mean(buf, axis=0): buf là danh sách các mảng 48 số. axis=0 nghĩa
        # là lấy trung bình THEO CHIỀU DANH SÁCH, cho ra một mảng 48 số (trung
        # bình của từng taxel). Nếu quên axis=0 sẽ ra MỘT con số duy nhất - sai.
        self.baseline = np.mean(buf, axis=0)
        return True

    def mean_sample(self, seconds):
        """Trung bình số thô trong `seconds`, vừa đo vừa ghi log.

        Lấy trung bình chứ không chụp một mẫu tức thời: pad đang được giữ yên
        ở đáy, nên chênh lệch giữa các mẫu trong cửa sổ này chỉ là nhiễu. Bản
        tức thời vẫn còn nguyên trong file quỹ đạo, gắn nhãn pha 'hold'.
        """
        buf, end = [], time.time() + seconds
        while time.time() < end:
            v = self.xela.sample()
            if v is not None:
                buf.append(v)
            self.log()
            time.sleep(1.0 / LOG_HZ)
        if not buf:
            return None
        return np.mean(buf, axis=0)


# =============================================================================
#  PHẦN 5 — press_one: MỘT CHU KỲ CHẠM HOÀN CHỈNH  (TRÁI TIM CỦA FILE)
# =============================================================================

def press_one(rec, host, approach_pose, q_approach, depths_mm, ring_change):
    """Một chu kỳ chạm tại một điểm. Trả về danh sách dict kết quả, mỗi độ sâu
    một phần tử."""
    reader = rec.reader

    # -------------------------------------------------------------------------
    # PHA 1/6 — TRANSIT: di chuyển tới điểm hover
    # -------------------------------------------------------------------------
    # Nhấc thẳng lên TRƯỚC. Các điểm hover chỉ cách mặt phantom ~10 mm, mà
    # đường đi của movej là đường cong trong không gian (nó nội suy thẳng trong
    # không gian GÓC KHỚP, không phải trong không gian toạ độ). Không nhấc thì
    # đường cong đó phình ra và pad quệt vào phantom trên đường đi.
    rec.phase = "transit"
    rec.origin = None        # chưa chạm -> chưa có mốc độ sâu
    rec.target_mm = 0.0
    here, _ = reader.latest()
    if here is not None:
        lift = RING_CHANGE_LIFT_M if ring_change else TRANSIT_LIFT_M
        up = np.array(here[:3]).copy()
        up[2] += lift        # cộng vào trục Z của hệ GỐC (thẳng đứng thật)
        # np.concatenate ghép hai mảng: 3 số vị trí mới + 3 số hướng giữ nguyên
        send_movel(host, np.concatenate([up, here[3:]]), poll=rec.log)
        wait_until_settled(reader, timeout=8.0, poll=rec.log)

    if q_approach is not None:
        send_movej(host, q_approach, poll=rec.log)   # đi bằng góc khớp đã kiểm
    else:
        send_movel(host, approach_pose, poll=rec.log)
    wait_until_settled(reader, timeout=8.0, poll=rec.log)

    # -------------------------------------------------------------------------
    # PHA 2/6 — SETTLE: chờ ổn định rồi đo baseline
    # -------------------------------------------------------------------------
    # Pad là vật liệu NHỚT-ĐÀN HỒI: ngay sau một lần ép nó nằm thấp hơn mức
    # ban đầu khoảng 35% biên độ lần ép, và sau cả một phút vẫn còn thấp ~15%.
    # Đo baseline quá sớm thì mức 0 của điểm này bị nhiễm bởi điểm trước.
    rec.phase = "settle"
    rec.baseline = None
    sleep_polling(SETTLE_S, rec.log)      # chờ 3 giây, vẫn ghi log
    if not rec.take_baseline():
        return [{"reason": "no_xela_data"}]

    approach_pose = np.asarray(approach_pose, dtype=float)
    # Cột thứ 2 của ma trận xoay = trục Z của công cụ, trong hệ toạ độ gốc.
    # Đây là hướng ép: tool +Z chỉ VÀO trong bề mặt.
    z_axis = rotvec_to_matrix(approach_pose[3:])[:, 2]

    # -------------------------------------------------------------------------
    # PHA 3/6 — APPROACH: đi xuống cho tới khi cảm biến báo chạm
    # -------------------------------------------------------------------------
    rec.phase = "approach"
    # Điểm đích đặt RẤT XA (20 mm phía dưới), cố tình. Ta không định đi tới đó;
    # ta định bị cắt ngang giữa đường. Nếu đi hết 20 mm mà không chạm thì đó là
    # dấu hiệu hiệu chuẩn sai, và sẽ báo no_contact.
    far = np.concatenate([approach_pose[:3]
                          + MAX_APPROACH_STEPS * APPROACH_STEP_M * z_axis,
                          approach_pose[3:]])

    def contact_pred():
        """Điều kiện dừng: đã chạm chưa?

        CÚ PHÁP: hàm lồng trong hàm (closure). Nó NHÌN THẤY biến `rec` của hàm
        bao ngoài mà không cần truyền vào. Định nghĩa ở đây thay vì ngoài cùng
        vì nó chỉ có nghĩa trong ngữ cảnh lần ép này.

        Quy ước của move_until: trả về None = đi tiếp, trả về bất cứ giá trị
        "thật" nào = dừng ngay.
        """
        peak, total = rec.read()[2:]   # [2:] lấy 2 phần tử cuối của tuple 4
        if peak is None:
            return None
        return (peak, total) if (peak >= CONTACT_PEAK_COUNTS
                                 and total >= CONTACT_TOTAL_COUNTS) else None

    trig, _ = move_until(host, reader, far, APPROACH_SPEED_MS, contact_pred,
                         rec.log,
                         # Hạn giờ = quãng đường / tốc độ + 8 giây dự phòng
                         timeout_s=MAX_APPROACH_STEPS * APPROACH_STEP_M
                         / APPROACH_SPEED_MS + 8.0)
    if trig is None:
        # Đi hết 20 mm mà không chạm được gì
        rec.phase = "retract"
        send_movel(host, approach_pose, poll=rec.log)
        wait_until_settled(reader, timeout=8.0, poll=rec.log)
        return [{"reason": "no_contact"}]

    contact_peak, contact_total = trig       # rã tuple mà contact_pred trả về
    pose_c, _ = reader.latest()
    contact_xyz = np.array(pose_c[:3])
    rec.origin = contact_xyz                 # TỪ ĐÂY độ sâu được tính từ đây
    approach_travel = float(np.linalg.norm(
        contact_xyz - approach_pose[:3])) * 1000.0
    # approach_travel = đi bao xa từ hover mới chạm. Con số này chính là khoảng
    # hở thật giữa pad và quả trứng tại điểm này -> rất hữu ích để biết quả
    # trứng có to hơn mô hình CAD hay không.

    results = []
    try:
        for d_mm in depths_mm:
            # -----------------------------------------------------------------
            # PHA 4/6 — PRESS: ép tới ĐÚNG độ sâu này
            # -----------------------------------------------------------------
            # Đây là một movel tới một điểm toạ độ TUYỆT ĐỐI, KHÔNG phải một
            # chuyển động bị cảm biến cắt ngang. Chính điều khiển vị trí mới
            # làm cho độ sâu lặp lại được. Predicate ở đây chỉ làm hai việc:
            # kết thúc sớm việc chờ khi đã tới nơi, và giữ các chốt an toàn
            # hoạt động suốt chuyển động.
            rec.phase = "press"
            rec.target_mm = d_mm
            target = np.concatenate([contact_xyz + (d_mm / 1000.0) * z_axis,
                                     approach_pose[3:]])
            # Dùng dict thay vì biến thường để closure bên dưới GHI vào được.
            # (Gán thẳng vào một biến ngoài trong closure sẽ tạo biến cục bộ
            # mới, trừ khi khai báo `nonlocal`. Dict tránh được rắc rối đó.)
            state = {"reason": None}

            def depth_pred(_d=d_mm):
                """Điều kiện dừng ép.

                CÚ PHÁP: `_d=d_mm` là một thủ thuật quan trọng. Nếu viết thẳng
                `d_mm` trong thân hàm, closure sẽ đọc giá trị của d_mm tại
                THỜI ĐIỂM GỌI chứ không phải lúc định nghĩa — và trong vòng
                for, d_mm đã đổi. Gán vào tham số mặc định sẽ "đóng băng" giá
                trị ngay lúc định nghĩa hàm.
                """
                _, _, peak, _total = rec.read()
                if peak is None:
                    return None

                # Chốt an toàn LUÔN xét theo ĐỈNH, không theo tổng: giới hạn
                # của module là về việc một taxel riêng lẻ bị quá tải, mà ép
                # nông chạm vào góc pad vẫn có thể gây ra điều đó.
                if peak >= MAX_PEAK_COUNTS:
                    state["reason"] = "over_range"
                    return "over_range"

                now = rec.depth_mm()
                if now >= HARD_TRAVEL_CAP_MM:
                    state["reason"] = "travel_cap"
                    return "travel_cap"
                if now >= _d - DEPTH_TOL_MM:
                    return "depth"        # tới đích -> kết thúc chờ
                return None               # chưa tới -> đi tiếp

            move_until(host, reader, target, PRESS_SPEED_MS, depth_pred,
                       rec.log,
                       timeout_s=d_mm / (PRESS_SPEED_MS * 1000.0) + 10.0)
            wait_until_settled(reader, timeout=5.0, poll=rec.log)

            # -----------------------------------------------------------------
            # PHA 5/6 — HOLD: giữ yên ở đáy và GHI PHÉP ĐO
            # -----------------------------------------------------------------
            rec.phase = "hold"
            vals = rec.mean_sample(DWELL_S)    # trung bình 0.5 giây
            pose_d, _ = reader.latest()
            actual_mm = float(np.linalg.norm(
                np.array(pose_d[:3]) - contact_xyz)) * 1000.0
            # ^ ĐO LẠI độ sâu THẬT từ robot, không tin vào con số đã đặt.
            #   Cột depth_actual_mm trong file summary lấy từ đây.

            if vals is None:
                results.append({"reason": "no_xela_data",
                                "target_mm": d_mm, "actual_mm": actual_mm})
                break

            dz = (vals - rec.baseline)[2::3]   # lại là 16 thành phần Z
            results.append({
                # `state["reason"] or "ok"`: toán tử `or` trả về vế trái nếu nó
                # "thật", ngược lại trả vế phải. None được coi là "giả", nên
                # None or "ok" cho ra "ok".
                "reason": state["reason"] or "ok",
                "target_mm": d_mm,
                "actual_mm": actual_mm,
                "peak": float(dz.max()),
                "total": float(np.abs(dz).sum()),
                # (dz >= ngưỡng) cho ra mảng True/False; .sum() đếm số True
                # (vì True = 1). Đây là số taxel thực sự có tải.
                "n_live": int((dz >= CONTACT_PEAK_COUNTS).sum()),
                "contact_peak": contact_peak,
                "contact_total": contact_total,
                "approach_mm": approach_travel,
                "contact_xyz": contact_xyz,
                "press_xyz": np.array(pose_d[:3]),
                "rot": approach_pose[3:],
                "raw": vals,              # 48 số thô tại đáy
                "base": rec.baseline,     # 48 số baseline tương ứng
            })
            if state["reason"] == "over_range":
                # Một taxel đã chạm trần; ép tới độ sâu kế tiếp chỉ làm nó bị
                # đè sâu thêm.
                break
    finally:
        # ---------------------------------------------------------------------
        # PHA 6/6 — RETRACT: rút ra
        # ---------------------------------------------------------------------
        # Đặt trong `finally` nên NÓ LUÔN CHẠY, kể cả khi pha ép ném lỗi. Nếu
        # không, một lỗi giữa chừng sẽ để pad nằm nguyên trong quả trứng dưới
        # áp lực. Đây là chi tiết an toàn, không phải cho gọn code.
        rec.phase = "retract"
        rec.target_mm = 0.0
        send_movel(host, np.concatenate([contact_xyz, approach_pose[3:]]),
                   poll=rec.log)                      # về điểm chạm
        wait_until_settled(reader, timeout=8.0, poll=rec.log)
        send_movel(host, approach_pose, poll=rec.log)  # về điểm hover
        wait_until_settled(reader, timeout=8.0, poll=rec.log)
        rec.origin = None

    return results


# =============================================================================
#  PHẦN 6 — HÀM PHỤ
# =============================================================================

def choose_out_names(base_dir):
    """Đặt tên cho lần ghi này, KHÔNG BAO GIỜ ghi đè file đã có.

    Vì sao quan trọng: file quỹ đạo là thứ duy nhất cho phép phân tích lại sau
    này mà không phải quay lại robot. Ghi đè nhầm là mất vĩnh viễn một buổi
    thí nghiệm.
    """
    os.makedirs(base_dir, exist_ok=True)   # exist_ok=True: có rồi thì thôi
    name = input("Specimen name for this recording "
                 "(blank for a timestamp): ").strip().replace(" ", "_")
    if not name:
        name = time.strftime("%Y%m%d_%H%M%S") + "_fixdepth"
    if os.path.exists(os.path.join(base_dir, f"{name}.csv")):
        n = 2
        while os.path.exists(os.path.join(base_dir, f"{name}_{n}.csv")):
            n += 1
        name = f"{name}_{n}"
        print(f"  that name exists - recording as '{name}' instead")
    return (os.path.join(base_dir, f"{name}.csv"),
            os.path.join(base_dir, f"{name}_summary.csv"))


def parse_depths(args):
    """Đổi tham số dòng lệnh thành danh sách độ sâu đã kiểm tra hợp lệ."""
    if args.depths:
        # split(",") cắt chuỗi "1,2,3" thành ["1","2","3"]
        # `if x.strip()` bỏ qua phần tử rỗng, để "1,2," không gây lỗi
        out = [float(x) for x in args.depths.split(",") if x.strip()]
    elif args.depth is not None:
        out = [float(args.depth)]
    else:
        out = list(PRESS_DEPTHS_MM)   # list() để không sửa nhầm hằng số gốc

    # Kiểm tra sớm, thất bại sớm — TRƯỚC khi robot nhúc nhích.
    if not out:
        raise SystemExit("no press depth given")
    if any(d <= 0 for d in out):
        raise SystemExit("press depths must be positive")
    if max(out) >= HARD_TRAVEL_CAP_MM:
        raise SystemExit(f"press depth must stay below the travel cap "
                         f"({HARD_TRAVEL_CAP_MM:.0f} mm)")
    return sorted(out)   # nông trước, sâu sau — bắt buộc cho chế độ nhiều mức


# =============================================================================
#  PHẦN 7 — main(): RÁP TẤT CẢ LẠI
# =============================================================================

def main():
    # --- 7.1 Khai báo tham số dòng lệnh ---
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses",
                    default=os.path.join(paths.DATA, "xela_poses_nano17reg.csv"),
                    help="pad-sized pose grid from make_xela_poses.py")
    ap.add_argument("--limit", type=int, help="first N poses only")
    ap.add_argument("--depth", type=float)
    ap.add_argument("--depths", help="ví dụ 1,2,3")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    # action="store_true": cờ bật/tắt, có mặt là True, vắng là False
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--motion-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    # LƯU Ý: argparse tự đổi gạch ngang thành gạch dưới:
    #        --motion-only  ->  args.motion_only

    depths = parse_depths(args)
    poses = pd.read_csv(args.poses)
    if args.limit:
        poses = poses.head(args.limit)

    # --- 7.2 Cửa thoát sớm: kiểm tra offline, không cần phần cứng ---
    if args.check:
        check_poses(poses, HARD_TRAVEL_CAP_MM)
        return

    # --- 7.3 In tóm tắt để người vận hành đọc TRƯỚC khi robot động đậy ---
    print(f"poses   : {len(poses)} from {args.poses}")
    print(f"depths  : {', '.join(f'{d:g}' for d in depths)} mm past first "
          f"contact   ({args.repeats} cycle(s) per pose)")
    print(f"guards  : abort a press at {MAX_PEAK_COUNTS:.0f} peak counts, "
          f"{HARD_TRAVEL_CAP_MM:.0f} mm travel cap")
    # Ước lượng thời gian: transit + settle + tìm chạm + ép + giữ + rút
    per_pose = (2.0 + SETTLE_S
                + MAX_APPROACH_STEPS * APPROACH_STEP_M / APPROACH_SPEED_MS * 0.5
                + sum(depths) / (PRESS_SPEED_MS * 1000.0)
                + len(depths) * DWELL_S + 3.0)
    print(f"estimate: ~{len(poses) * args.repeats * per_pose / 60:.0f} min")
    if args.dry_run:
        print("\n--dry-run: nothing sent to the robot.")
        return

    # --- 7.4 Kết nối cảm biến ---
    host = select_host()
    xela = XelaReader()
    try:
        xela.start()
        xela.wait_for_data()
        print("XELA OK.")
    except (RuntimeError, TimeoutError) as e:
        # URSim không có gì để chạm, nên kiểm tra chuyển động không cần cảm
        # biến. Ngoài trường hợp đó thì TỪ CHỐI: tín hiệu xúc giác là chốt bảo
        # vệ va chạm DUY NHẤT — chạy không có nó là ép mù.
        if not args.motion_only:
            raise
        print(f"XELA unavailable ({e.__class__.__name__}) - using a synthetic "
              "reader for the motion check.")
        xela = SimXelaReader()
        xela.start()

    # --- 7.5 Kết nối luồng pose robot ---
    reader = RobotPoseReader(host)
    reader.connect()
    reader.start()            # .start() -> Python gọi run() trong luồng nền
    t0 = time.time()
    while reader.latest()[0] is None:
        if reader.error is not None:
            raise reader.error      # ném lại lỗi mà luồng nền đã bắt được
        if time.time() - t0 > 5.0:
            raise TimeoutError("no pose from the robot realtime stream")
        time.sleep(0.05)
    print("Robot pose stream OK.")

    # --- 7.6 Giải động học ngược cho TOÀN BỘ chuỗi, TRƯỚC khi di chuyển ---
    #
    # Vì sao giải trước chứ không giải từng pose lúc chạy?
    #   1. Phát hiện pose không với tới được TRƯỚC khi robot đi nửa chừng
    #   2. Phát hiện xoắn cáp tích luỹ — chỉ thấy được khi nhìn cả chuỗi
    #   3. Không để bộ điều khiển tự chọn nhánh nghiệm (xem send_movej)
    print("\nsolving joint targets for the whole sequence ...")
    seed = UR5_IK_SEED
    q_list, unsolved, over = [], [], []
    for i, (_, row) in enumerate(poses.iterrows()):
        # poses.iterrows() sinh ra (chỉ_số_hàng, dữ_liệu_hàng).
        # Dấu _ nghĩa là "có nhận nhưng không dùng tới".
        # enumerate(...) bọc thêm một bộ đếm i chạy từ 0.
        ap_pose = np.array([row["approach_x"], row["approach_y"],
                            row["approach_z"], row["approach_rx"],
                            row["approach_ry"], row["approach_rz"]])
        q, ok = ur5_ik_near(ap_pose, seed)
        if not ok:
            unsolved.append(i)
            q_list.append(None)
            continue
        seed = q           # NỐI CHUỖI: nghiệm này thành điểm xuất phát cho
        q_list.append(q)   # pose kế tiếp -> quỹ đạo khớp liên tục, không nhảy
        if np.max(np.abs(np.degrees(q))) > 360.0:
            over.append(i)

    if unsolved:
        print(f"  {len(unsolved)} pose(s) have no IK solution: {unsolved[:10]}"
              "  (these will be SKIPPED)")
    if over:
        # TỪ CHỐI chạy, không phải cảnh báo rồi chạy tiếp. Vượt giới hạn khớp
        # nghĩa là cáp cảm biến sẽ bị cuốn.
        print(f"\n*** REFUSING TO RUN: {len(over)} pose(s) exceed +/-360 deg "
              f"joint limits: {over[:10]}")
        reader.stop_reading()
        xela.stop()
        return

    # --- 7.7 Chốt cuối cùng của con người ---
    # input() chặn ở đây cho tới khi người vận hành bấm Enter. Cố ý: đây là
    # khoảnh khắc cuối trước khi kim loại chuyển động.
    if args.motion_only:
        input(f"\nMOTION ONLY: visiting {len(poses)} approach pose(s). "
              "Enter to start ...")
    else:
        input(f"\nAbout to press {len(poses)} pose(s) to "
              f"{', '.join(f'{d:g}' for d in depths)} mm past contact. "
              "Supervise, hand on the e-stop. Enter to start ...")

    # --- 7.8 Chuẩn bị ghi dữ liệu ---
    traj_path, summ_path = choose_out_names(OUT_DIR)
    rows, summary = [], []
    rec = Recorder(xela, reader, rows)
    # `rows` được truyền VÀO Recorder. Python truyền list theo THAM CHIẾU, nên
    # Recorder.log() thêm vào đúng cái list này; main() nhìn thấy ngay.

    def save():
        """Ghi cả hai file CSV. Định nghĩa trong main() để dùng chung biến."""
        with open(traj_path, "w", newline="") as f:
            # newline="" là BẮT BUỘC cho module csv, nếu không trên một số hệ
            # thống file sẽ có dòng trống xen kẽ.
            w = csv.writer(f)
            w.writerow(TRAJ_HEAD)
            w.writerows(rows)
        with open(summ_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(SUMMARY_HEAD)
            w.writerows(summary)
        print(f"\nsaved {len(rows)} rows -> {traj_path}")
        print(f"saved {len(summary)} press rows -> {summ_path}")

    def summary_row(i, rep, strip, r):
        """Đổi một dict kết quả thành một dòng CSV.

        Khi lần ép thất bại (no_contact, unsolvable...) thì không có dữ liệu
        cảm biến, nên phải ĐỆM các ô trống cho đủ số cột — nếu không file CSV
        sẽ có các dòng dài ngắn khác nhau và pandas đọc vào sẽ hỏng.
        """
        if "raw" not in r:
            return ([i, rep, strip, r.get("target_mm", ""),
                     f"{r['actual_mm']:.3f}" if "actual_mm" in r else "",
                     r["reason"]] + [""] * 15
                    + [""] * len(RAW_HEAD) + [""] * len(BASE_HEAD))
        c, p, rot = r["contact_xyz"], r["press_xyz"], r["rot"]
        return ([i, rep, strip, f"{r['target_mm']:.2f}",
                 f"{r['actual_mm']:.3f}", r["reason"],
                 f"{r['peak']:.0f}", f"{r['total']:.0f}", r["n_live"],
                 f"{r['contact_peak']:.0f}", f"{r['contact_total']:.0f}",
                 f"{r['approach_mm']:.2f}",
                 f"{c[0]:.5f}", f"{c[1]:.5f}", f"{c[2]:.5f}",
                 f"{p[0]:.5f}", f"{p[1]:.5f}", f"{p[2]:.5f}",
                 f"{rot[0]:.5f}", f"{rot[1]:.5f}", f"{rot[2]:.5f}"]
                + [f"{v:.0f}" for v in r["raw"]]
                + [f"{v:.0f}" for v in r["base"]])

    # --- 7.9 VÒNG LẶP CHÍNH ---
    prev_ring = None
    n_over = 0
    try:
        for i, (_, row) in enumerate(poses.iterrows()):
            # row.get("strip", -1): lấy cột strip, nếu file không có cột đó
            # thì trả -1 thay vì ném lỗi.
            strip = int(row.get("strip", -1))
            approach = [row["approach_x"], row["approach_y"], row["approach_z"],
                        row["approach_rx"], row["approach_ry"],
                        row["approach_rz"]]
            q_i = q_list[i]
            if q_i is None:
                print(f"  pose {i+1}/{len(poses)}: no IK solution - skipped")
                summary.append(summary_row(i, 0, strip, {"reason": "unsolvable"}))
                continue      # bỏ qua pose này, sang pose kế tiếp

            for rep in range(args.repeats):
                rec.pose_i, rec.rep = i, rep
                try:
                    if args.motion_only:
                        rec.phase = "transit"
                        send_movej(host, q_i, poll=rec.log)
                        wait_until_settled(reader, timeout=8.0, poll=rec.log)
                        results = [{"reason": "motion_only"}]
                    else:
                        results = press_one(
                            rec, host, approach, q_i, depths,
                            # ring_change chỉ True khi THỰC SỰ đổi vòng và
                            # đang ở lần lặp đầu (lần lặp sau vẫn ở chỗ cũ)
                            ring_change=(prev_ring is not None
                                         and strip != prev_ring and rep == 0))
                except XelaStalled as e:
                    # Cảm biến chết giữa chừng = mất chốt an toàn duy nhất
                    print(f"\n*** XELA STREAM STALLED: {e}")
                    emergency_stop(host)
                    summary.append(summary_row(i, rep, strip,
                                               {"reason": "xela_stalled"}))
                    # Ném KeyboardInterrupt để nhảy xuống except/finally bên
                    # dưới — nơi đã có sẵn code lưu file và đóng kết nối.
                    raise KeyboardInterrupt

                for r in results:
                    summary.append(summary_row(i, rep, strip, r))
                    if "raw" in r:
                        print(f"  pose {i+1}/{len(poses)} rep {rep+1}: "
                              f"{r['actual_mm']:5.2f} mm  peak {r['peak']:5.0f} "
                              f"total {r['total']:6.0f}  "
                              f"{r['n_live']:2d} taxel(s)"
                              + ("" if r["reason"] == "ok"
                                 else f"  [{r['reason']}]"))
                    else:
                        print(f"  pose {i+1}/{len(poses)} rep {rep+1}: "
                              f"[{r['reason']}]")

                # Đếm số pose LIÊN TIẾP chạm trần. Một hai lần là bình thường
                # (chạm vào góc pad). Ba lần liên tiếp nghĩa là có vấn đề hệ
                # thống: độ sâu quá sâu với mẫu này, hoặc pad đang tiếp xúc
                # nhọn hơn nhiều so với dự kiến.
                if any(r["reason"] == "over_range" for r in results):
                    n_over += 1
                    if n_over >= MAX_OVER_RANGE_POSES:
                        print(f"\n*** {n_over} poses in a row hit the peak "
                              "ceiling - stopping. ***")
                        emergency_stop(host)
                        raise KeyboardInterrupt
                else:
                    n_over = 0       # reset khi có một pose bình thường
            prev_ring = strip
    except KeyboardInterrupt:
        # Bắt cả Ctrl-C của người dùng LẪN các lần raise ở trên
        print("\nstopped")
    finally:
        # LUÔN chạy: dừng luồng, đóng cảm biến, VÀ LƯU FILE.
        # Đây là lý do một lần chạy bị Ctrl-C giữa chừng vẫn giữ được dữ liệu
        # đã thu thập được tới thời điểm đó.
        reader.stop_reading()
        xela.stop()
        save()


# =============================================================================
#  PHẦN 8 — BẢNG TRA CỨU CÚ PHÁP PYTHON ĐÃ DÙNG
# =============================================================================
#
#  d[2::3]                   lát cắt [đầu:cuối:bước] -> lấy mọi phần tử thứ 3
#                            kể từ index 2 (ở đây: các thành phần Z)
#  a, b = x, y               rã tuple, gán nhiều biến cùng lúc
#  f"{x:.3f}"                chuỗi f, định dạng 3 chữ số thập phân
#  [f(x) for x in xs]        list comprehension
#  [... for i in A for j in B]  comprehension hai vòng, A là vòng ngoài
#  lambda / hàm là giá trị   hàm truyền được vào hàm khác (predicate, poll)
#  def f(_d=value)           đóng băng giá trị vào tham số mặc định — cần khi
#                            tạo closure bên trong vòng for
#  with lock:                tự khoá khi vào, tự mở khi ra (kể cả khi có lỗi)
#  try/except/finally        finally LUÔN chạy — dùng cho việc rút pad ra và
#                            lưu file
#  A or B                    trả A nếu A "thật", ngược lại trả B
#  X if cond else Y          toán tử ba ngôi
#  dict.get(k, mặc_định)     lấy khoá, không có thì trả mặc định thay vì lỗi
#  enumerate(xs)             sinh (chỉ_số, phần_tử)
#  _ (dấu gạch dưới)         "có nhận nhưng không dùng"
#  np.mean(buf, axis=0)      trung bình THEO CHIỀU danh sách -> mảng 48 số
#                            (quên axis=0 sẽ ra một con số duy nhất - sai)
#  np.array_equal(a, b)      so sánh cả mảng, trả về MỘT True/False
#  (arr >= k).sum()          đếm số phần tử thoả điều kiện (True = 1)
#  np.linalg.norm(v)         độ dài vector = khoảng cách Euclid
#  struct.unpack("!i", b)    giải mã nhị phân; ! = big-endian, i = int 4 byte
#  b"..."                    chuỗi BYTE (khác chuỗi ký tự "...")
#  threading.Lock / Event    khoá và cờ để các luồng phối hợp an toàn
#  daemon=True               luồng nền bị giết khi chương trình chính kết thúc
#
# =============================================================================


if __name__ == "__main__":
    # CHẶN KHÔNG CHO CHẠY. Đây là tài liệu, không phải chương trình.
    print(__doc__)
    print("=" * 78)
    print("ĐÂY LÀ BẢN CHÚ GIẢI ĐỂ ĐỌC, KHÔNG PHẢI ĐỂ CHẠY.")
    print("Bản chạy thật:  python3 Xela_sensor/palpation/xela_fixed_depth.py")
    print("=" * 78)
