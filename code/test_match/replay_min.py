#!/usr/bin/env python3
"""`replay_min.py` —— 极小二进制回放格式（单局 blob + shard 分片），writer + reader + CLI。

一句话：**`seed` + 双方每回合的操作序列 ⇒ 逐位相同的一局**（引擎确定性见
`docs/ppo_design_20261117.md` §1.1），所以回放里只需要存这两样东西，其余全是冗余。

## 两层结构

```
.rpl   单局文件 = shard（1 局/1 帧）        ← 便于"一条命令写一局"
.rpls  shard   = 多局（局数 varint 可变，8 / 32 / 256 / 10000 都行）
```

### 单局 blob（`RPLM`，位打包）
```
magic 4B "RPLM" | ver 1B | engine_id 1B | seed varint | n_rounds varint
<body: 位流>
  每回合: round_cont 1bit(1=上一回合+1) [+ 9bit 绝对回合(仅断裂时)]
          (n_ops0,n_ops1) 联合前缀码 0/10/110/1110/1111+6bit+6bit
          op0 流 | op1 流          ← **按列分通道**：先 p0 的整条流，再 p1 的
  每个 op: type 4bit + 按类型只有需要的字段
      BUILD(11)/闪电(21)/EMP(22)/护盾(23)/闪避(24): x 5bit + y 5bit
      UPGRADE(12): tower_id 8bit(255=escape→+8bit) + 目标 4bit（16 个合法值查表）
      DOWNGRADE(13): tower_id 8bit
      基地升级(31/32): 只有 4bit 类型
```
为什么这么窄（都有实测依据，见 §4.5）：
`x,y ∈ [0,18]`（`MAP_SIZE=19`）⇒ 5 bit；实测 `tower_id ≤ 48`、`n_ops/侧/回合 ≤ 2`；
`UPGRADE` 的目标类型只有 16 个合法值（`TowerType` 的 1/2/3/4 + 11/12/13 + 21/22/23 +
31/32/33 + 41/42/43）⇒ 4 bit 查表。`n_ops` 的真实分布极偏（~87% 是 0、~11% 是 1）⇒ 用一元码。

### shard（`RPLS`，块级独立压缩帧 + footer 索引 ⇒ **O(1) 随机读**）
```
[header] magic 4B | ver 1B | frame_codec 1B | engine_id 1B | n_games varint | n_frames varint
         created_at u32 | seed0 varint | iter varint | run_name str | config_id str | notes str
[frame i] codec( 该帧若干局的 blob **裸拼接** )      ← 每帧**独立**可解，默认 256 局/帧
[footer]  帧绝对偏移 varint×n_frames | 每帧局数 varint×n_frames
          | 每局 blob 长 varint×n_games | 每局 game_id 增量 varint×n_games
          | footer_len u32 | magic 4B "RPLF"
```
读单局 = 读 footer（几 KB）→ seek 到那一帧 → inflate 一帧（256 局 ≈ 150 KB）→ 按 `offset_in_frame`
切片。顺序读全量时就是逐帧流式解压，没有额外损失。

## 用法（详见 `docs/replay_min_format_20261130.md` §6）
```
python code/test_match/replay_min.py encode --dump state_dump.json --out a.rpl
python code/test_match/replay_min.py decode --in a.rpl --out ops.json
python code/test_match/replay_min.py verify --dump state_dump.json --trace trace.json
python code/test_match/replay_min.py shard --dumps <dir> --out s.rpls --frame-games 256
python code/test_match/replay_min.py shard-get --in s.rpls --game-id 1007
python code/test_match/replay_min.py bench --dumps <dir> --out report.json
```
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
# 常量 / 规格
# ══════════════════════════════════════════════════════════════════════════════
MAGIC_GAME = b"RPLM"
MAGIC_SHARD = b"RPLS"
MAGIC_FOOTER = b"RPLF"
VER = 1

#: 引擎版本标识（1B 枚举）。**引擎一改，旧回放就可能失效** ⇒ 必须随文件走。
ENGINE_CPP = 1
ENGINE_NAMES = {ENGINE_CPP: "cpp_engine: pybind over Ant-Game/game/src (official C++ source)"}

TYPE_CODES = (11, 12, 13, 21, 22, 23, 24, 31, 32)
TYPE_INDEX = {t: i for i, t in enumerate(TYPE_CODES)}
#: UPGRADE 的 `arg1` 只有这 16 个合法值（见 `Ant-Game/SDK/utils/constants.py:TowerType`）
UPGRADE_TARGETS = (1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43)
TARGET_INDEX = {t: i for i, t in enumerate(UPGRADE_TARGETS)}
OP_NAMES = {11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE", 21: "LIGHTNING", 22: "EMP",
            23: "DEFLECTOR", 24: "EVASION", 31: "BASE_GEN", 32: "BASE_ANT"}

FRAME_GAMES_DEFAULT = 256
CODE_RAW, CODE_ZLIB, CODE_ZSTD = 0, 1, 2
CODEC_NAMES = {CODE_RAW: "raw", CODE_ZLIB: "zlib", CODE_ZSTD: "zstd"}

# 位宽（改这里就是改格式 ⇒ 记得同时升 VER）
W_TYPE = 4
W_XY = 5
W_ID = 8
W_TARGET = 4


# ══════════════════════════════════════════════════════════════════════════════
# 基础工具：位流 / varint
# ══════════════════════════════════════════════════════════════════════════════
class BitWriter:
    """LSB-first 位流：第 1 个 bit 落在第 1 个字节的最低位。"""

    __slots__ = ("_acc", "_n", "_out")

    def __init__(self) -> None:
        self._acc = 0
        self._n = 0
        self._out = bytearray()

    def write(self, value: int, width: int) -> None:
        if width <= 0:
            return
        v = int(value)
        if v < 0 or v >= (1 << width):
            raise ValueError(f"值 {v} 装不进 {width} bit")
        self._acc |= v << self._n
        self._n += width
        while self._n >= 8:
            self._out.append(self._acc & 0xFF)
            self._acc >>= 8
            self._n -= 8

    def finish(self) -> bytes:
        if self._n:
            self._out.append(self._acc & 0xFF)
            self._acc = 0
            self._n = 0
        return bytes(self._out)


class BitReader:
    __slots__ = ("_d", "_pos", "_acc", "_n")

    def __init__(self, data: bytes) -> None:
        self._d = data
        self._pos = 0
        self._acc = 0
        self._n = 0

    def read(self, width: int) -> int:
        while self._n < width:
            if self._pos >= len(self._d):
                raise EOFError("位流提前结束")
            self._acc |= self._d[self._pos] << self._n
            self._pos += 1
            self._n += 8
        v = self._acc & ((1 << width) - 1)
        self._acc >>= width
        self._n -= width
        return v


def _put_varint(buf: bytearray, value: int) -> None:
    v = int(value)
    if v < 0:
        raise ValueError(f"varint 不接受负数: {v}")
    while True:
        b = v & 0x7F
        v >>= 7
        buf.append(b | (0x80 if v else 0))
        if not v:
            return


def _get_varint(data: bytes, pos: int) -> tuple[int, int]:
    out = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise EOFError("varint 越界")
        b = data[pos]
        pos += 1
        out |= (b & 0x7F) << shift
        if not (b & 0x80):
            return out, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint 太长")


def _put_str(buf: bytearray, s: str) -> None:
    b = (s or "").encode("utf-8")
    _put_varint(buf, len(b))
    buf += b


def _get_str(data: bytes, pos: int) -> tuple[str, int]:
    n, pos = _get_varint(data, pos)
    return data[pos:pos + n].decode("utf-8", errors="replace"), pos + n


# ══════════════════════════════════════════════════════════════════════════════
# 单局 blob：位打包
# ══════════════════════════════════════════════════════════════════════════════
def _w_xy(bw: BitWriter, v: int) -> None:
    """5bit；31 = escape ⇒ 再 8bit 存 `v-31`（覆盖 0..286）。"""
    if 0 <= v < 31:
        bw.write(v, W_XY)
    else:
        bw.write(31, W_XY)
        bw.write(v - 31, 8)


def _r_xy(br: BitReader) -> int:
    v = br.read(W_XY)
    return v if v != 31 else 31 + br.read(8)


def _w_id(bw: BitWriter, v: int) -> None:
    """8bit；255 = escape ⇒ 再 8bit 存 `v-255`（覆盖 0..510）。"""
    if 0 <= v < 255:
        bw.write(v, W_ID)
    else:
        bw.write(255, W_ID)
        bw.write(v - 255, 8)


def _r_id(br: BitReader) -> int:
    v = br.read(W_ID)
    return v if v != 255 else 255 + br.read(8)


def _w_counts(bw: BitWriter, n0: int, n1: int) -> None:
    """`n_ops0/n_ops1` 的**联合**前缀码。实测 ~88% 的"侧·回合"是 0 个 op，
    所以把最常见的四种组合直接塞进 1-4 bit（比两侧各用一元码再省 ~1 bit/回合 ≈ 36 B/局）：

    `0`→(0,0) / `10`→(1,0) / `110`→(0,1) / `1110`→(1,1) / `1111`+6bit+6bit→其它(0..63)。
    """
    if n0 == 0 and n1 == 0:
        bw.write(0, 1)
    elif n0 == 1 and n1 == 0:
        bw.write(0b01, 2)
    elif n0 == 0 and n1 == 1:
        bw.write(0b011, 3)
    elif n0 == 1 and n1 == 1:
        bw.write(0b0111, 4)
    else:
        bw.write(0b1111, 4)
        bw.write(n0, 6)
        bw.write(n1, 6)


def _r_counts(br: BitReader) -> tuple[int, int]:
    if br.read(1) == 0:
        return 0, 0
    if br.read(1) == 0:
        return 1, 0
    if br.read(1) == 0:
        return 0, 1
    if br.read(1) == 0:
        return 1, 1
    return br.read(6), br.read(6)


def _varint_len(v: int) -> int:
    n = 1
    v = int(v)
    while v >= 0x80:
        v >>= 7
        n += 1
    return n


def op_bits(tok) -> int:
    """一个 op 实际占多少 bit（给文档 §4 的"每 op bit"表用）。"""
    t = int(tok[0])
    if t in (11, 21, 22, 23, 24):
        return W_TYPE + 2 * W_XY
    if t == 12:
        return W_TYPE + W_ID + W_TARGET
    if t == 13:
        return W_TYPE + W_ID
    if t in (31, 32):
        return W_TYPE
    raise ValueError(f"未知 op 类型 {t}")


def _enc_op(bw: BitWriter, tok) -> None:
    """把 `Operation.to_protocol_tokens()` 的 token 列表写进位流。

    ⚠️ token 长度是**类型决定的**（`model.py:to_protocol_tokens`）：13 → 2 个，31/32 → 1 个，
    其余 → 3 个 ⇒ 格式里不需要存长度，读回来逐条相等。
    """
    t = int(tok[0])
    try:
        code = TYPE_INDEX[t]
    except KeyError:
        raise ValueError(f"未知 op 类型 {t}（tokens={tok}）") from None
    bw.write(code, W_TYPE)
    if t in (11, 21, 22, 23, 24):
        if len(tok) != 3:
            raise ValueError(f"类型 {t} 应为 3 个 token，实际 {tok}")
        _w_xy(bw, int(tok[1]))
        _w_xy(bw, int(tok[2]))
    elif t == 12:
        if len(tok) != 3:
            raise ValueError(f"类型 12 应为 3 个 token，实际 {tok}")
        _w_id(bw, int(tok[1]))
        try:
            bw.write(TARGET_INDEX[int(tok[2])], W_TARGET)
        except KeyError:
            raise ValueError(f"UPGRADE 目标类型 {tok[2]} 不在已知的 16 个合法值里 "
                             f"(tokens={tok})") from None
    elif t == 13:
        if len(tok) != 2:
            raise ValueError(f"类型 13 应为 2 个 token，实际 {tok}")
        _w_id(bw, int(tok[1]))
    else:  # 31 / 32
        if len(tok) != 1:
            raise ValueError(f"类型 {t} 应为 1 个 token，实际 {tok}")


def _dec_op(br: BitReader) -> list[int]:
    t = TYPE_CODES[br.read(W_TYPE)]
    if t in (11, 21, 22, 23, 24):
        return [t, _r_xy(br), _r_xy(br)]
    if t == 12:
        return [t, _r_id(br), UPGRADE_TARGETS[br.read(W_TARGET)]]
    if t == 13:
        return [t, _r_id(br)]
    return [t]


def split_history(history) -> list[tuple[int, list, list]]:
    """`ops_history` 的每条 = `[op0..., None, op1...]` → `[(round, ops0, ops1), ...]`。"""
    out = []
    for i, entry in enumerate(history):
        if not isinstance(entry, (list, tuple)):
            raise ValueError(f"ops_history[{i}] 不是 list")
        if None in entry:
            sep = list(entry).index(None)
            out.append((i, list(entry[:sep]), list(entry[sep + 1:])))
        else:
            out.append((i, list(entry), []))
    return out


def encode_game(seed: int, history, *, engine_id: int = ENGINE_CPP) -> bytes:
    """`ops_history` → 单局 blob。"""
    rounds = split_history(history)
    if not rounds:
        raise ValueError("没有回合")
    bw = BitWriter()
    prev = -1
    for rnd, ops0, ops1 in rounds:
        if rnd == prev + 1:
            bw.write(1, 1)
        else:
            bw.write(0, 1)
            bw.write(rnd, 9)
        _w_counts(bw, len(ops0), len(ops1))
        for tok in ops0:
            _enc_op(bw, tok)
        for tok in ops1:
            _enc_op(bw, tok)
        prev = rnd
    head = bytearray(MAGIC_GAME)
    head.append(VER)
    head.append(int(engine_id))
    _put_varint(head, int(seed))
    _put_varint(head, len(rounds))
    return bytes(head) + bw.finish()


def decode_game(blob: bytes) -> dict:
    """单局 blob → {seed, engine_id, n_rounds, rounds:[(r, ops0, ops1)], history:[...]}。"""
    if not blob.startswith(MAGIC_GAME):
        raise ValueError(f"不是 RPLM 单局 blob（头 4 字节 = {blob[:4]!r}）")
    pos = 4
    ver = blob[pos]
    pos += 1
    if ver != VER:
        raise ValueError(f"版本不支持: {ver}")
    engine_id = blob[pos]
    pos += 1
    seed, pos = _get_varint(blob, pos)
    n_rounds, pos = _get_varint(blob, pos)
    br = BitReader(blob[pos:])
    rounds = []
    prev = -1
    for _ in range(n_rounds):
        if br.read(1):
            rnd = prev + 1
        else:
            rnd = br.read(9)
        n0, n1 = _r_counts(br)
        ops0 = [_dec_op(br) for _ in range(n0)]
        ops1 = [_dec_op(br) for _ in range(n1)]
        rounds.append((rnd, ops0, ops1))
        prev = rnd
    history = [ops0 + [None] + ops1 for _, ops0, ops1 in rounds]
    return {"seed": seed, "engine_id": engine_id, "n_rounds": n_rounds,
            "rounds": rounds, "history": history}


# ══════════════════════════════════════════════════════════════════════════════
# 压缩后端（zlib 标准库必有；zstd 仅在装了模块或有 CLI 时可用）
# ══════════════════════════════════════════════════════════════════════════════
class ZstdBackend:
    """zstd 支持：优先 Python 模块（`zstandard`/`pyzstd`/`zstd`），否则用 `zstd` 命令行。

    **默认不引入新依赖**：本机没装任何 zstd 模块 ⇒ 自动退到 `zstd.exe`（`D:/anaconda3/Library/bin`）。
    两者都没有时 `available()` 返回 False，调用方跳过这一档并在报告里注明。
    """

    def __init__(self) -> None:
        self.mod = None
        self.mod_name = ""
        self.exe = ""
        for name in ("zstandard", "pyzstd", "zstd"):
            try:
                self.mod = __import__(name)
                self.mod_name = name
                break
            except Exception:  # noqa: BLE001
                continue
        if self.mod is None:
            for cand in ("zstd", "zstd.exe"):
                p = shutil.which(cand)
                if p:
                    self.exe = p
                    break
            if not self.exe:
                for p in (r"D:/anaconda3/Library/bin/zstd.exe", r"C:/mingw64/bin/zstd.exe"):
                    if Path(p).is_file():
                        self.exe = p
                        break

    def available(self) -> bool:
        return bool(self.mod is not None or self.exe)

    def describe(self) -> str:
        if self.mod is not None:
            return f"python-module:{self.mod_name}"
        if self.exe:
            return f"cli:{self.exe}"
        return "unavailable"

    def compress(self, data: bytes, level: int = 19) -> bytes:
        if self.mod is not None:
            name = self.mod_name
            if name == "zstandard":
                return self.mod.ZstdCompressor(level=level).compress(data)
            if name == "pyzstd":
                return self.mod.compress(data, level_or_option=level)
            return self.mod.compress(data, level)
        out = subprocess.run([self.exe, f"-{level}", "-q", "-c"], input=data,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return out.stdout

    def decompress(self, data: bytes) -> bytes:
        if self.mod is not None:
            name = self.mod_name
            if name == "zstandard":
                return self.mod.ZstdDecompressor().decompress(data)
            if name == "pyzstd":
                return self.mod.decompress(data)
            return self.mod.decompress(data)
        out = subprocess.run([self.exe, "-d", "-q", "-c"], input=data,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return out.stdout


_ZSTD: ZstdBackend | None = None


def zstd_backend() -> ZstdBackend:
    global _ZSTD
    if _ZSTD is None:
        _ZSTD = ZstdBackend()
    return _ZSTD


def compress(data: bytes, codec: int, level: int = 9) -> bytes:
    if codec == CODE_RAW:
        return data
    if codec == CODE_ZLIB:
        return zlib.compress(data, level)
    if codec == CODE_ZSTD:
        return zstd_backend().compress(data)
    raise ValueError(f"未知 codec {codec}")


def decompress(data: bytes, codec: int) -> bytes:
    if codec == CODE_RAW:
        return data
    if codec == CODE_ZLIB:
        return zlib.decompress(data)
    if codec == CODE_ZSTD:
        return zstd_backend().decompress(data)
    raise ValueError(f"未知 codec {codec}")


def codec_id(name: str) -> int:
    n = (name or "zlib").lower()
    if n == "raw":
        return CODE_RAW
    if n == "zlib":
        return CODE_ZLIB
    if n == "zstd":
        if not zstd_backend().available():
            raise SystemExit("[x] 本机没有 zstd（既无模块也无 CLI）⇒ 这一档跳过")
        return CODE_ZSTD
    raise ValueError(f"未知 codec 名 {name}")


# ══════════════════════════════════════════════════════════════════════════════
# shard：块级独立压缩帧 + footer 索引
# ══════════════════════════════════════════════════════════════════════════════
DEFAULT_PROVENANCE = {
    "run_name": "", "iter": 0, "config_id": "", "seed0": 0,
    "created_at": 0, "notes": "",
}


class ShardWriter:
    """写 shard；局数可变、帧独立压缩、footer 留索引。

    滚动策略（二者可选其一，也可都不设 = 单文件写完）：
      · `roll_every_games=32`  ⇒ 每 32 局（≈ PPO 一个 iter）换一个文件
      · `roll_at_bytes=8_000_000` ⇒ 当前文件压缩后超过 ~8 MB 就换
    命名：`out/shard.rpls` → `out/shard_0001.rpls`、`_0002`…
    """

    def __init__(self, path, *, frame_games: int = FRAME_GAMES_DEFAULT, codec: int = CODE_ZLIB,
                 provenance: dict | None = None, roll_every_games: int = 0,
                 roll_at_bytes: int = 0) -> None:
        self.base = Path(path)
        if not self.base.suffix:
            self.base = self.base.with_suffix(".rpls")
        self.frame_games = max(1, int(frame_games))
        self.codec = int(codec)
        self.prov = dict(DEFAULT_PROVENANCE)
        if provenance:
            for k, v in provenance.items():
                if k in self.prov and v is not None:
                    self.prov[k] = v
        self.roll_every_games = int(roll_every_games)
        self.roll_at_bytes = int(roll_at_bytes)
        self.paths: list[Path] = []
        self._idx = 0
        self._open()

    # —— 内部 ——
    def _open(self) -> None:
        if self.roll_every_games or self.roll_at_bytes:
            self._idx += 1
            p = self.base.with_name(f"{self.base.stem}_{self._idx:04d}{self.base.suffix}")
        else:
            p = self.base
        self.path = p
        self._tmp = tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024)
        self._frame_blobs: list[bytes] = []
        self._frame_rel: list[int] = []
        self._frame_counts: list[int] = []
        self._lens: list[int] = []
        self._ids: list[int] = []
        self._bytes = 0
        self._closed = False

    def _flush_frame(self) -> None:
        if not self._frame_blobs:
            return
        # 帧内就是 blob 的**裸拼接**：每局长度在 footer 里已有 ⇒ 不再写长度前缀（省 ~2B/局）
        payload = b"".join(self._frame_blobs)
        comp = compress(payload, self.codec)
        self._frame_rel.append(self._tmp.tell())
        self._tmp.write(comp)
        self._frame_counts.append(len(self._frame_blobs))
        self._bytes += len(comp)
        self._frame_blobs = []

    def add_game(self, game_id: int, blob: bytes) -> None:
        # 滚动：**在写入前**判断，避免 close() 之后又被 __exit__ 写一个空 shard
        if self._ids and (
            (self.roll_every_games and len(self._ids) >= self.roll_every_games)
            or (self.roll_at_bytes and self._bytes >= self.roll_at_bytes)
        ):
            self.close()
            self._open()
        gid = int(game_id)
        if self._ids and gid <= self._ids[-1]:
            raise ValueError(f"game_id 必须严格递增（{gid} <= {self._ids[-1]}）")
        self._ids.append(gid)
        self._lens.append(len(blob))
        self._frame_blobs.append(blob)
        if len(self._frame_blobs) >= self.frame_games:
            self._flush_frame()

    def _header_bytes(self, n_games: int) -> bytes:
        buf = bytearray(MAGIC_SHARD)
        buf.append(VER)
        buf.append(self.codec)
        buf.append(ENGINE_CPP)
        _put_varint(buf, n_games)
        _put_varint(buf, len(self._frame_rel))
        buf += struct.pack("<I", int(self.prov.get("created_at") or 0))
        _put_varint(buf, int(self.prov.get("seed0") or 0))
        _put_varint(buf, int(self.prov.get("iter") or 0))
        _put_str(buf, str(self.prov.get("run_name") or ""))
        _put_str(buf, str(self.prov.get("config_id") or ""))
        _put_str(buf, str(self.prov.get("notes") or ""))
        return bytes(buf)

    def _footer_bytes(self, header_len: int) -> bytes:
        body = bytearray()
        for rel in self._frame_rel:
            _put_varint(body, header_len + rel)
        for c in self._frame_counts:
            _put_varint(body, c)
        for n in self._lens:
            _put_varint(body, n)
        prev = 0
        for i, gid in enumerate(self._ids):
            _put_varint(body, gid if i == 0 else gid - prev)
            prev = gid
        body += struct.pack("<I", len(body))
        body += MAGIC_FOOTER
        return bytes(body)

    def close(self) -> Path:
        """把 spool 的帧 + header + footer 落盘；返回文件路径。空文件不会被写出来。"""
        if self._closed:
            return self.path
        if not self._ids:
            if self.paths:
                self._closed = True
                return self.paths[-1]
        self._flush_frame()
        head = self._header_bytes(len(self._ids))
        self._tmp.seek(0)
        body = self._tmp.read()
        foot = self._footer_bytes(len(head))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(head)
            f.write(body)
            f.write(foot)
        self._tmp.close()
        self.paths.append(self.path)
        self._frame_rel = []
        self._closed = True
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class ShardReader:
    """读 shard：footer 索引常驻内存 ⇒ `get_game(game_id)` 是 O(1)（一次 inflate 一帧）。"""

    def __init__(self, path) -> None:
        self.path = Path(path)
        self._f = open(self.path, "rb")
        size = self._f.seek(0, 2)
        head_probe = self._read_at(0, min(4096, size))
        if not head_probe.startswith(MAGIC_SHARD):
            raise ValueError(f"不是 RPLS shard（头 4 字节 = {head_probe[:4]!r}）")
        pos = 4
        ver = head_probe[pos]
        pos += 1
        if not isinstance(ver, int):
            raise ValueError("坏头部")
        self.ver = ver
        self.codec = head_probe[pos]
        pos += 1
        self.engine_id = head_probe[pos]
        pos += 1
        self.n_games, pos = _get_varint(head_probe, pos)
        self.n_frames, pos = _get_varint(head_probe, pos)
        self.created_at = struct.unpack("<I", head_probe[pos:pos + 4])[0]
        pos += 4
        self.seed0, pos = _get_varint(head_probe, pos)
        self.iter, pos = _get_varint(head_probe, pos)
        self.run_name, pos = _get_str(head_probe, pos)
        self.config_id, pos = _get_str(head_probe, pos)
        self.notes, pos = _get_str(head_probe, pos)
        self.header_len = pos

        # ── footer ──
        if size < 8:
            raise ValueError("文件太短")
        tail = self._read_at(size - 8, 8)
        flen = struct.unpack("<I", tail[:4])[0]
        if tail[4:8] != MAGIC_FOOTER:
            raise ValueError("footer magic 不对（文件被截断？）")
        foot = self._read_at(size - 8 - flen, flen)
        p = 0
        self.frame_offsets = []
        for _ in range(self.n_frames):
            v, p = _get_varint(foot, p)
            self.frame_offsets.append(v)
        self.frame_counts = []
        for _ in range(self.n_frames):
            v, p = _get_varint(foot, p)
            self.frame_counts.append(v)
        self.lens = []
        for _ in range(self.n_games):
            v, p = _get_varint(foot, p)
            self.lens.append(v)
        self.ids = []
        prev = 0
        for i in range(self.n_games):
            v, p = _get_varint(foot, p)
            gid = v if i == 0 else prev + v
            self.ids.append(gid)
            prev = gid
        self.footer_len = len(foot) + 8
        # 帧内偏移（前缀和）+ 每局的帧号
        self._game_frame = []
        self._game_off = []
        for fi, cnt in enumerate(self.frame_counts):
            off = 0
            for k in range(cnt):
                gi = sum(self.frame_counts[:fi]) + k
                self._game_off.append(off)
                self._game_frame.append(fi)
                off += self.lens[gi]
        self._frame_cache: dict[int, bytes] = {}
        self._id_to_k = {gid: k for k, gid in enumerate(self.ids)}

    # —— 底层 ——
    def _read_at(self, off: int, n: int) -> bytes:
        self._f.seek(off)
        d = self._f.read(n)
        if len(d) != n:
            raise EOFError(f"读 {off}+{n} 越界（文件 {self.path.stat().st_size}B）")
        return d

    def frame_bytes(self, fi: int) -> bytes:
        """解压第 `fi` 帧（带缓存）。"""
        hit = self._frame_cache.get(fi)
        if hit is not None:
            return hit
        start = self.frame_offsets[fi]
        end = (self.frame_offsets[fi + 1] if fi + 1 < self.n_frames
               else self._f.seek(0, 2) - self.footer_len)
        raw = decompress(self._read_at(start, end - start), self.codec)
        self._frame_cache[fi] = raw
        if len(self._frame_cache) > 2:                    # 只留最近两帧，避免吃内存
            for k in list(self._frame_cache)[:-2]:
                self._frame_cache.pop(k, None)
        return raw

    def get_game_blob(self, *, game_id: int | None = None, k: int | None = None) -> bytes:
        if k is None:
            if game_id is None:
                raise ValueError("要么给 game_id，要么给 k")
            try:
                k = self._id_to_k[int(game_id)]
            except KeyError:
                raise KeyError(f"shard 里没有 game_id={game_id}") from None
        fi = self._game_frame[k]
        raw = self.frame_bytes(fi)
        off = self._game_off[k]
        n = self.lens[k]
        blob = raw[off:off + n]
        if not blob.startswith(MAGIC_GAME):
            raise ValueError(f"game[{k}] 切片不是 RPLM（索引坏了）")
        return blob

    def get_game(self, *, game_id: int | None = None, k: int | None = None) -> dict:
        blob = self.get_game_blob(game_id=game_id, k=k)
        d = decode_game(blob)
        d["game_id"] = self.ids[k if k is not None else self._id_to_k[int(game_id)]]
        return d

    def iter_games(self):
        for k, gid in enumerate(self.ids):
            yield gid, self.get_game_blob(k=k)

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def info(self) -> dict:
        return {"path": str(self.path), "ver": self.ver,
                "codec": CODEC_NAMES.get(self.codec, self.codec),
                "engine_id": self.engine_id,
                "engine": ENGINE_NAMES.get(self.engine_id, "?未知"),
                "n_games": self.n_games, "n_frames": self.n_frames,
                "frame_games": (self.frame_counts[0] if self.frame_counts else 0),
                "header_bytes": self.header_len, "footer_bytes": self.footer_len,
                "frame_bytes": [self.frame_offsets[i + 1] - self.frame_offsets[i]
                                if i + 1 < self.n_frames
                                else (self.path.stat().st_size - self.footer_len - self.frame_offsets[i])
                                for i in range(self.n_frames)][:8],
                "total_bytes": self.path.stat().st_size,
                "bytes_per_game": self.path.stat().st_size / max(1, self.n_games),
                "provenance": {"run_name": self.run_name, "iter": self.iter,
                               "config_id": self.config_id, "seed0": self.seed0,
                               "created_at": self.created_at, "notes": self.notes}}


# ══════════════════════════════════════════════════════════════════════════════
# 真引擎重放
# ══════════════════════════════════════════════════════════════════════════════
class _Op:
    __slots__ = ("op_type", "arg0", "arg1")

    def __init__(self, t: int, a0: int = -1, a1: int = -1):
        self.op_type = int(t)
        self.arg0 = int(a0)
        self.arg1 = int(a1)


def _op_obj(tok) -> _Op:
    if len(tok) == 3:
        return _Op(tok[0], tok[1], tok[2])
    if len(tok) == 2:
        return _Op(tok[0], tok[1], -1)
    return _Op(tok[0], -1, -1)


def engine_ready() -> None:
    """把 `Ant-Game` / `code` / `code/cpp_engine` 放进 sys.path 并加 DLL 目录。"""
    import os
    repo = Path(__file__).resolve().parents[2]
    for p in (repo / "Ant-Game", repo / "code", repo / "code" / "cpp_engine"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        os.add_dll_directory(str(repo / "code" / "cpp_engine"))
    except (AttributeError, OSError):
        pass


def replay_rounds(seed: int, rounds, *, cold_illegal: bool = False,
                  on_round=None) -> object:
    """用**真 C++ 引擎**按 `(round, ops0, ops1)` 重放；返回终局 state。

    `on_round(state)` 在每回合 `advance_round()` 之后被调用 —— 与 `match_via_sdk.py` 里
    `state_to_text(state)` 的那一拍**完全对齐**（所以能和采集到的逐回合指纹逐位比较）。
    """
    engine_ready()
    from my_ai.az_intent.game_state_facade import GameStateFacade

    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=cold_illegal)
    for _rnd, ops0, ops1 in rounds:
        state.apply_operation_list(0, [_op_obj(t) for t in ops0])
        state.apply_operation_list(1, [_op_obj(t) for t in ops1])
        state.advance_round()
        if on_round is not None:
            on_round(state)
    return state


def replay_verify(seed: int, rounds, trace: dict, *, max_report: int = 3) -> dict:
    """逐回合比对（hp/coins/塔数/蚁数/全状态 sha1）+ 终局。返回报告 dict。"""
    from replay_state_fp import state_record

    records = trace["records"]
    bad: list[dict] = []
    got: list[dict] = []

    def _hook(st):
        rec, sha = state_record(st)
        rec["sha1"] = sha
        got.append(rec)

    state = replay_rounds(seed, rounds, on_round=_hook)
    fields = ("round", "hp", "coins", "n_towers", "n_ants", "terminal", "winner", "sha1")
    for i in range(min(len(records), len(got))):
        for f in fields:
            if records[i].get(f) != got[i].get(f):
                bad.append({"round": i, "field": f, "orig": records[i].get(f),
                            "replay": got[i].get(f)})
                break
        if len(bad) >= max_report:
            break
    ok = (not bad and len(records) == len(got))
    fin = got[-1] if got else {}
    return {
        "ok": bool(ok),
        "n_rounds_orig": len(records), "n_rounds_replay": len(got),
        "rounds_equal": len(records) == len(got),
        "rounds_compared": min(len(records), len(got)),
        "first_diffs": bad[:max_report],
        "final_hp_orig": records[-1]["hp"] if records else None,
        "final_hp_replay": fin.get("hp"),
        "final_terminal_orig": records[-1].get("terminal") if records else None,
        "final_terminal_replay": fin.get("terminal"),
        "final_winner_orig": records[-1].get("winner") if records else None,
        "final_winner_replay": fin.get("winner"),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 官方 JSON replay（对比基线，一局 = 一个 JSON，结构与 state_dump_to_replay.py 相同）
# ══════════════════════════════════════════════════════════════════════════════
def _op_json(t, a0=None, a1=None) -> dict:
    """op token → 亚军检查器要的对象。

    ⚠️ 1 个 token 的 op（基地升级 31/32）在原版 `state_dump_to_replay.py:_op_obj(t, a0, a1=None)`
    里会直接 `TypeError: _op_obj() missing 1 required positional argument: 'a0'`（实测 2026-11-30）。
    这里补成最小形式 `{"type": t}` ⇒ 基线**更小**（对基线不利、对结论保守）。
    """
    if a0 is None:
        return {"type": int(t)}
    v = int(a0)
    w = int(a1) if a1 is not None else v
    return {"type": int(t), "id": v, "args": w, "pos": {"x": v, "y": w}}


def official_json_replay(dump: dict) -> bytes:
    """等价于 `code/my_ai/distill_top2/state_dump_to_replay.py` 的输出（逐字节同一结构）。"""
    seed = int(dump.get("seed", 0) or 0)
    hist = dump.get("ops_history") or []
    state0 = dump.get("state") or dump.get("round_state") or dump.get("snapshot")
    if state0 is None:
        state0 = {k: v for k, v in dump.items() if k not in ("seed", "snapshot_round", "ops_history")}
    out = []
    for i, entry in enumerate(hist):
        if None in entry:
            sep = list(entry).index(None)
            op0 = [_op_json(*t) for t in entry[:sep]]
            op1 = [_op_json(*t) for t in entry[sep + 1:]]
        else:
            op0 = [_op_json(*t) for t in entry]
            op1 = []
        rec = {"seed": seed, "round": i, "op0": op0, "op1": op1}
        if i == 0:
            rec["round_state"] = state0
        out.append(rec)
    return json.dumps(out, ensure_ascii=False).encode("utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════
def _load_dump(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_encode(a) -> int:
    dump = _load_dump(a.dump)
    blob = encode_game(int(dump["seed"]), dump["ops_history"])
    codec = codec_id(a.codec)
    with ShardWriter(a.out, frame_games=1, codec=codec,
                     provenance={"run_name": a.run_name, "notes": "single game",
                                 "seed0": int(dump["seed"])}) as w:
        w.add_game(int(dump.get("game_id", dump["seed"])), blob)
    p = Path(a.out)
    print(f"[ok] blob={len(blob)}B file={p.stat().st_size}B codec={CODEC_NAMES[codec]} "
          f"rounds={len(dump['ops_history'])} -> {p}")
    return 0


def cmd_decode(a) -> int:
    with ShardReader(a.inp) as r:
        if a.game_id is not None:
            d = r.get_game(game_id=int(a.game_id))
        else:
            d = r.get_game(k=0)
    hist = d["history"]
    if a.out:
        Path(a.out).write_text(json.dumps({
            "seed": d["seed"], "engine_id": d["engine_id"],
            "ops_history": hist}, ensure_ascii=False), encoding="utf-8")
        print(f"[ok] {len(hist)} 回合 -> {a.out}")
    else:
        print(f"seed={d['seed']} engine={d['engine_id']} rounds={len(hist)} "
              f"ops={sum(len(h) - 1 for h in hist)}")
        print(json.dumps(hist[:2], ensure_ascii=False))
    return 0


def cmd_info(a) -> int:
    with ShardReader(a.inp) as r:
        print(json.dumps(r.info(), ensure_ascii=False, indent=1))
    return 0


def cmd_verify(a) -> int:
    dump = _load_dump(a.dump)
    trace = json.loads(Path(a.trace).read_text(encoding="utf-8"))
    blob = encode_game(int(dump["seed"]), dump["ops_history"])
    dec = decode_game(blob)
    hist_ok = dec["history"] == dump["ops_history"]
    rep = replay_verify(dec["seed"], dec["rounds"], trace)
    rep["history_equal"] = bool(hist_ok)
    rep["blob_bytes"] = len(blob)
    rep["ok"] = bool(rep["ok"] and hist_ok)
    print(json.dumps(rep, ensure_ascii=False))
    return 0 if rep["ok"] else 1


def cmd_shard(a) -> int:
    dumps = sorted(Path(a.dumps).glob(a.glob))
    if not dumps:
        print(f"[x] {a.dumps} 里没有 {a.glob}")
        return 1
    codec = codec_id(a.codec)
    prov = {"run_name": a.run_name, "config_id": a.config_id, "iter": a.iter,
            "created_at": a.created_at, "notes": a.notes,
            "seed0": int(_load_dump(dumps[0]).get("seed", 0))}
    with ShardWriter(a.out, frame_games=a.frame_games, codec=codec, provenance=prov,
                     roll_every_games=a.roll_every, roll_at_bytes=a.roll_bytes) as w:
        for i, p in enumerate(dumps):
            d = _load_dump(p)
            blob = encode_game(int(d["seed"]), d["ops_history"])
            w.add_game(int(d.get("game_id", i + 1)), blob)   # 1 起：与 bench 的 1..G 一致
    print(f"[ok] {len(dumps)} 局 -> {[str(p) for p in w.paths]} "
          f"frame_games={a.frame_games} codec={CODEC_NAMES[codec]}")
    return 0


def cmd_shard_get(a) -> int:
    import time
    t0 = time.perf_counter()
    with ShardReader(a.inp) as r:
        blob = r.get_game_blob(game_id=int(a.game_id))
        d = decode_game(blob)
    ms = (time.perf_counter() - t0) * 1000.0
    if a.out:
        Path(a.out).write_text(json.dumps({"seed": d["seed"], "ops_history": d["history"]},
                                          ensure_ascii=False), encoding="utf-8")
    print(f"[ok] game_id={a.game_id} {len(blob)}B {len(d['history'])}回合 "
          f"{ms:.2f}ms -> {a.out or '(未写文件)'}")
    return 0


def cmd_bench(a) -> int:
    """§4 的体积实测：①官方 JSON / ②裸 / ③zlib / ④zstd / ⑤块帧 shard 分档 + 随机读耗时。"""
    import statistics
    import time

    dumps_dir = Path(a.dumps)
    dumps = sorted(dumps_dir.glob(a.glob))
    if len(dumps) < 1:
        print(f"[x] {dumps_dir} 里没有 {a.glob}")
        return 1
    if a.limit:
        dumps = dumps[:a.limit]
    print(f"[bench] {len(dumps)} 局 from {dumps_dir}", flush=True)

    zstd_ok = zstd_backend().available()
    print(f"[bench] zstd={zstd_backend().describe()}", flush=True)

    per_game = []
    blobs: list[tuple[int, bytes]] = []
    op_hist: dict[str, int] = {}
    bits_by_type: dict[str, int] = {}
    for i, p in enumerate(dumps):
        d = _load_dump(p)
        seed = int(d["seed"])
        hist = d["ops_history"]
        blob = encode_game(seed, hist)
        rec = {"dump": p.name, "seed": seed, "rounds": len(hist),
               "ops": sum(len(h) - 1 for h in hist),
               "op_bits": sum(op_bits(t) for h in hist for t in h if t is not None),
               "blob": len(blob),
               "official_json": len(official_json_replay(d)),
               "rpl_raw": 0, "rpl_zlib": 0, "rpl_zstd": 0}
        rec["header_bytes"] = 6 + _varint_len(seed) + _varint_len(len(hist))
        rec["framing_bits"] = len(blob) * 8 - rec["op_bits"] - rec["header_bytes"] * 8
        for t in (t for h in hist for t in h if t is not None):
            nm = OP_NAMES.get(int(t[0]), str(t[0]))
            op_hist[nm] = op_hist.get(nm, 0) + 1
            bits_by_type[nm] = bits_by_type.get(nm, 0) + op_bits(t)
        for codec, key in ((CODE_RAW, "rpl_raw"), (CODE_ZLIB, "rpl_zlib"),
                           (CODE_ZSTD, "rpl_zstd")):
            if codec == CODE_ZSTD and not zstd_ok:
                continue
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "one.rpl"
                with ShardWriter(out, frame_games=1, codec=codec) as w:
                    w.add_game(seed, blob)
                rec[key] = out.stat().st_size
        per_game.append(rec)
        blobs.append((seed, blob))
        if (i + 1) % 20 == 0:
            print(f"[bench]   {i + 1}/{len(dumps)}", flush=True)

    def agg(key):
        vals = [r[key] for r in per_game if r.get(key)]
        return {"mean": statistics.fmean(vals), "max": max(vals), "min": min(vals),
                "median": statistics.median(vals), "n": len(vals)} if vals else {}

    ops = [r["ops"] for r in per_game]
    op_stat = {"mean": statistics.fmean(ops), "max": max(ops), "min": min(ops),
               "median": statistics.median(ops)}
    # ── ⑤ 块帧 shard：按局数分档 ──
    curves = {}
    for G in a.shard_sizes:
        g = min(int(G), 100000)
        codec = codec_id("zlib")
        t_build = time.perf_counter()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "s.rpls"
            with ShardWriter(out, frame_games=a.frame_games, codec=codec,
                             provenance={"run_name": "bench", "seed0": blobs[0][0],
                                         "notes": f"G={g}"}) as w:
                for k in range(g):
                    seed, blob = blobs[k % len(blobs)]
                    w.add_game(k + 1, blob)          # game_id 用 1..G（严格递增）
            text = out.read_bytes()
            with ShardReader(out) as r:
                info = r.info()
                # 随机读：20 个不同 game_id
                import random as _rnd
                rng = _rnd.Random(20261130)
                picks = [rng.randrange(1, g + 1) for _ in range(min(20, g))]
                lat = []
                for gid in picks:
                    t0 = time.perf_counter()
                    r.get_game_blob(game_id=gid)
                    lat.append((time.perf_counter() - t0) * 1000.0)
                lat.sort()
            curves[str(g)] = {
                "n_games": g, "frame_games": a.frame_games,
                "total_bytes": len(text),
                "bytes_per_game": len(text) / g,
                "header_bytes": info["header_bytes"],
                "footer_bytes": info["footer_bytes"],
                "n_frames": info["n_frames"],
                "frame_mean_bytes": (len(text) - info["header_bytes"] - info["footer_bytes"])
                                    / max(1, info["n_frames"]),
                "index_bytes_per_game": info["footer_bytes"] / g,
                "build_seconds": time.perf_counter() - t_build,
                "random_read_median_ms": lat[len(lat) // 2] if lat else 0.0,
                "random_read_p95_ms": lat[int(0.95 * (len(lat) - 1))] if lat else 0.0,
                "random_read_n": len(lat),
            }
        print(f"[bench] shard G={g}: {curves[str(g)]['bytes_per_game']:.1f} B/局 "
              f"(header {info['header_bytes']}B, footer {info['footer_bytes']}B, "
              f"frames {info['n_frames']}) rand_read {curves[str(g)]['random_read_median_ms']:.2f}ms",
              flush=True)

    report = {
        "n_games": len(per_game),
        "dumps_dir": str(dumps_dir),
        "zstd": zstd_backend().describe(),
        "op_total": op_stat,
        "op_kinds": op_hist,
        "bits_by_type_total": bits_by_type,
        "bits_per_op_by_type": {k: bits_by_type[k] / max(1, op_hist[k]) for k in op_hist},
        "op_bits_mean": statistics.fmean([r["op_bits"] for r in per_game]),
        "bit_budget": {
            "blob_bits_mean": statistics.fmean([r["blob"] * 8 for r in per_game]),
            "op_bits_mean": statistics.fmean([r["op_bits"] for r in per_game]),
            "header_bits_mean": statistics.fmean([r["header_bytes"] * 8 for r in per_game]),
            "framing_bits_mean": statistics.fmean([r["framing_bits"] for r in per_game]),
            "framing_bits_per_round": statistics.fmean(
                [r["framing_bits"] / max(1, r["rounds"]) for r in per_game]),
            "op_bits_per_op": statistics.fmean(
                [r["op_bits"] / max(1, r["ops"]) for r in per_game]),
        },
        "tiers": {
            "official_json": agg("official_json"),
            "rpl_raw": agg("rpl_raw"),
            "rpl_zlib": agg("rpl_zlib"),
            "rpl_zstd": agg("rpl_zstd") if zstd_ok else {},
            "blob_only": agg("blob"),
        },
        "shard_curves": curves,
        "per_game": per_game,
    }
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[bench] -> {a.out}")
    print(json.dumps({k: report[k] for k in ("n_games", "op_total", "tiers", "op_kinds")},
                     ensure_ascii=False, indent=1))
    return 0


def cmd_verify_dir(a) -> int:
    """整个目录：每局 encode → decode → 真引擎重放 → 逐位比对（§3 的证据表）。"""
    import statistics
    import time

    dumps = sorted(Path(a.dumps).glob(a.glob))
    tdir = Path(a.traces)
    rows = []
    for i, p in enumerate(dumps):
        name = p.name.replace("dump_", "trace_")
        tp = tdir / name
        if not tp.is_file():
            print(f"[skip] 没有对应的 trace: {tp}")
            continue
        t0 = time.perf_counter()
        dump = _load_dump(p)
        trace = json.loads(tp.read_text(encoding="utf-8"))
        blob = encode_game(int(dump["seed"]), dump["ops_history"])
        dec = decode_game(blob)
        rep = replay_verify(dec["seed"], dec["rounds"], trace)
        rep["history_equal"] = dec["history"] == dump["ops_history"]
        rep["ok"] = bool(rep["ok"] and rep["history_equal"])
        rep["name"] = p.stem.replace("dump_", "")
        rep["seed"] = dec["seed"]
        rep["blob_bytes"] = len(blob)
        rep["ops"] = sum(len(h) - 1 for h in dump["ops_history"])
        rep["seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(rep)
        if (i + 1) % 20 == 0 or not rep["ok"]:
            print(f"[verify] {i + 1}/{len(dumps)} ok={sum(1 for r in rows if r['ok'])} "
                  f"bad={sum(1 for r in rows if not r['ok'])}", flush=True)
    ok = sum(1 for r in rows if r["ok"])
    summ = {
        "n": len(rows), "ok": ok, "fail": len(rows) - ok,
        "all_equal": ok == len(rows) and len(rows) > 0,
        "rounds_mean": statistics.fmean(r["n_rounds_orig"] for r in rows) if rows else 0,
        "ops_mean": statistics.fmean(r["ops"] for r in rows) if rows else 0,
        "blob_bytes_mean": statistics.fmean(r["blob_bytes"] for r in rows) if rows else 0,
        "rounds_compared_total": sum(r["rounds_compared"] for r in rows),
        "failures": [r for r in rows if not r["ok"]],
        "per_game": rows,
    }
    if a.out:
        Path(a.out).write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[verify] -> {a.out}")
    print(f"[verify] DONE games={len(rows)} ok={ok} fail={len(rows) - ok} "
          f"rounds_total={summ['rounds_compared_total']} "
          f"mean_rounds={summ['rounds_mean']:.1f} mean_ops={summ['ops_mean']:.1f} "
          f"mean_blob={summ['blob_bytes_mean']:.1f}B")
    return 0 if summ["all_equal"] else 1


def cmd_selftest(a) -> int:
    """不依赖引擎的自检：合成各种 op（含 escape）→ 编码 → 解码 → 逐条相等。"""
    hist = [
        [[11, 0, 0], [12, 0, 1], None],
        [[13, 3], [21, 18, 18], [22, 0, 5], None, [23, 9, 9], [24, 18, 0], [31], [32]],
        [[12, 250, 43], [12, 500, 11], [13, 500], [11, 17, 3], None, [31]],
        [None, [21, 1, 2], [12, 480, 22]],
        [[11, 1, 1], [11, 2, 2], [11, 3, 3], [11, 4, 4], [11, 5, 5], None],
    ]
    blob = encode_game(123456789, hist)
    dec = decode_game(blob)
    ok = dec["history"] == hist and dec["seed"] == 123456789
    print(f"[selftest] blob={len(blob)}B rounds={len(hist)} ops={sum(len(h) - 1 for h in hist)} "
          f"equal={ok}")
    if not ok:
        for i, (x, y) in enumerate(zip(hist, dec["history"])):
            if x != y:
                print(f"  第一处差异 round={i}\n  orig={x}\n  back={y}")
                break
    # shard 往返（raw / zlib / zstd，后者仅在可用时）
    codecs = [CODE_RAW, CODE_ZLIB]
    if zstd_backend().available():
        codecs.append(CODE_ZSTD)
    for codec in codecs:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.rpls"
            with ShardWriter(p, frame_games=2, codec=codec) as w:
                for k in range(5):
                    w.add_game(1000 + k, blob)
            with ShardReader(p) as r:
                got = [r.get_game_blob(game_id=1001), r.get_game_blob(game_id=1004)]
                ok2 = all(g == blob for g in got) and r.n_games == 5
            print(f"[selftest] shard codec={CODEC_NAMES[codec]} ok={ok2} "
                  f"bytes/game={p.stat().st_size / 5:.1f}")
            ok = ok and ok2
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="极小二进制回放格式 (RPLM/RPLS)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("encode", help="dump json -> 单局 .rpl")
    p.add_argument("--dump", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--codec", default="zlib", choices=("raw", "zlib", "zstd"))
    p.add_argument("--run-name", default="")
    p.set_defaults(func=cmd_encode)

    p = sub.add_parser("decode", help=".rpl/.rpls -> ops json")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--game-id", type=int, default=None)
    p.set_defaults(func=cmd_decode)

    p = sub.add_parser("info", help="看 shard 头/footer")
    p.add_argument("--in", dest="inp", required=True)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("verify", help="dump+trace -> 编码/解码/真引擎重放逐位比对")
    p.add_argument("--dump", required=True)
    p.add_argument("--trace", required=True)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("shard", help="一堆 dump -> 一个 shard")
    p.add_argument("--dumps", required=True)
    p.add_argument("--glob", default="dump_*.json")
    p.add_argument("--out", required=True)
    p.add_argument("--frame-games", type=int, default=FRAME_GAMES_DEFAULT)
    p.add_argument("--codec", default="zlib", choices=("raw", "zlib", "zstd"))
    p.add_argument("--run-name", default="")
    p.add_argument("--config-id", default="")
    p.add_argument("--iter", type=int, default=0)
    p.add_argument("--created-at", type=int, default=0)
    p.add_argument("--notes", default="")
    p.add_argument("--roll-every", type=int, default=0)
    p.add_argument("--roll-bytes", type=int, default=0)
    p.set_defaults(func=cmd_shard)

    p = sub.add_parser("shard-get", help="按 game_id 随机读一局")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--game-id", type=int, required=True)
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_shard_get)

    p = sub.add_parser("verify-dir", help="整个目录逐局 encode/decode/重放比对")
    p.add_argument("--dumps", required=True)
    p.add_argument("--traces", required=True)
    p.add_argument("--glob", default="dump_*.json")
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_verify_dir)

    p = sub.add_parser("bench", help="§4 体积/随机读实测")
    p.add_argument("--dumps", required=True)
    p.add_argument("--glob", default="dump_*.json")
    p.add_argument("--out", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--frame-games", type=int, default=FRAME_GAMES_DEFAULT)
    p.add_argument("--shard-sizes", type=int, nargs="*",
                   default=[8, 32, 256, 1000, 10000])
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("selftest", help="合成用例的编解码往返自检")
    p.set_defaults(func=cmd_selftest)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
